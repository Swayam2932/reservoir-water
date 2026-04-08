# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
FastAPI application for the Reservoir Water Environment.
"""

import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import gradio as gr
from fastapi.responses import RedirectResponse

try:
    from openenv.core.env_server.http_server import create_app
except Exception as e:
    raise ImportError("openenv is required for the web interface. Install dependencies.")

# Our internal models
from reservoir_water.models import ReservoirWaterAction, ReservoirWaterObservation, ReservoirWaterConfig
from reservoir_water.server.reservoir_water_environment import ReservoirWaterEnvironment

# Meta Core dependencies for the UI
from reservoir_water.reservoir_env.environment import ReservoirEnv
from reservoir_water.reservoir_env.tasks.task1_easy   import get_task1_config, TASK_HORIZON as H1, TASK_ID as T1
from reservoir_water.reservoir_env.tasks.task2_medium import get_task2_config, TASK_HORIZON as H2, TASK_ID as T2
from reservoir_water.reservoir_env.tasks.task3_hard   import get_task3_config, TASK_HORIZON as H3, TASK_ID as T3
from reservoir_water.graders.grader_task1 import grade as grade1
from reservoir_water.graders.grader_task2 import grade as grade2
from reservoir_water.graders.grader_task3 import grade as grade3
from reservoir_water.baseline.agents import RandomAgent, GreedyAgent, GeminiAgent

# Create the standard OpenEnv app
app = create_app(
    ReservoirWaterEnvironment,
    ReservoirWaterAction,
    ReservoirWaterObservation,
    env_name="reservoir_water",
    max_concurrent_envs=1,
)

# ─────────────────────────────────────────────────────────────────────────────
# Gradio UI Integration (Mounted to OpenEnv app)
# ─────────────────────────────────────────────────────────────────────────────

TASKS_UI = {
    "Task 1 — Easy   (2 reservoirs, 30 days)":   (T1, get_task1_config, H1, grade1),
    "Task 2 — Medium (3 reservoirs, 180 days)":  (T2, get_task2_config, H2, grade2),
    "Task 3 — Hard   (5 reservoirs, 365 days + drought)": (T3, get_task3_config, H3, grade3),
}
ALGO_LABELS = ["Random Agent", "Greedy Agent", "Balance Agent", "Gemini Agent"]
COLORS      = ["steelblue", "darkorange", "seagreen", "crimson", "purple"]

def make_fig(history, capacities, task_id, agent_name, score):
    n   = len(capacities)
    days= [h["day"] for h in history]
    sto = np.array([h["storage"]  for h in history])
    ov  = np.array([h["overflow"] for h in history])
    sh  = np.array([h["shortage"] for h in history])
    rew = np.array([h["reward"]   for h in history])
    
    # Safely compute action transfers (if available in history)
    if "action" in history[0] and len(history[0]["action"]) > 0:
        tr = np.array([np.array(h["action"]).sum() for h in history])
    else:
        tr = np.zeros_like(days)
        
    dr  = [h.get("drought", False) for h in history]

    fig = plt.figure(figsize=(14, 11))
    fig.suptitle(f"{task_id}  |  {agent_name}  |  Score: {score:.4f}",
                 fontsize=12, fontweight="bold")
    gs = gridspec.GridSpec(3, 2, figure=fig, hspace=0.52, wspace=0.38)

    ax = fig.add_subplot(gs[0, :])
    for i in range(n):
        ax.plot(days, sto[:, i], color=COLORS[i%len(COLORS)], linewidth=1.5,
                label=f"Res {i+1}")
    if any(dr):
        dd = [d for d, b in zip(days, dr) if b]
        ax.axvspan(min(dd), max(dd), alpha=0.12, color="red", label="Drought")
    ax.set_title("Reservoir Storage"); ax.legend(fontsize=8, ncol=n+1)
    ax.grid(alpha=0.3); ax.set_xlabel("Day"); ax.set_ylabel("Storage")

    ax = fig.add_subplot(gs[1, 0])
    ax.plot(days, np.cumsum(rew), color="purple")
    ax.set_title("Cumulative Reward"); ax.grid(alpha=0.3); ax.set_xlabel("Day")

    ax = fig.add_subplot(gs[1, 1])
    ax.bar(days, ov.sum(1),  color="crimson", alpha=0.7, width=1, label="Overflow")
    ax.bar(days, -sh.sum(1), color="orange",  alpha=0.7, width=1, label="Shortage")
    ax.set_title("Events"); ax.legend(fontsize=8); ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 0])
    ax.bar(days, tr, color="teal", alpha=0.7, width=1)
    ax.set_title("Transfer Volume"); ax.grid(alpha=0.3); ax.set_xlabel("Day")

    ax = fig.add_subplot(gs[2, 1])
    vals = [ov.sum(), sh.sum(), tr.sum()]
    if sum(vals) > 0:
        ax.pie(vals, labels=["Overflow","Shortage","Transfer"],
               autopct="%1.1f%%", colors=["crimson","orange","teal"])
    ax.set_title("Cost Breakdown")
    fig.tight_layout()
    return fig

def run_episode_ui(task_label, algo_label, api_key, progress=gr.Progress()):
    task_id, config_fn, horizon, grade_fn = TASKS_UI[task_label]
    config = config_fn()
    env    = ReservoirEnv(config, horizon=horizon, task_id=task_id)

    if   algo_label == "Random Agent": agent = RandomAgent(seed=42)
    elif algo_label == "Greedy Agent": agent = GreedyAgent()
    elif algo_label == "Balance Agent":
        from reservoir_water.baseline.agents import BalanceAgent
        try:
            agent = BalanceAgent()
        except Exception:
            agent = GreedyAgent() # safe fallback if BalanceAgent lacks __init__
    else:
        key = (api_key or "").strip() or os.environ.get("GEMINI_API_KEY", "")
        if not key:
            return None, "⚠️ Gemini Agent requires an API key.", ""
        agent = GeminiAgent(api_key=key)

    obs  = env.reset(); done = False; step = 0
    progress(0, desc="Running…")
    while not done:
        obs, _, done, _ = env.step(agent(obs, config))
        step += 1
        if step % max(1, horizon // 20) == 0:
            progress(step / horizon, desc=f"Day {step}/{horizon}…")

    from reservoir_water.reservoir_env.models import EpisodeResult
    h  = env.state()["history"]
    ep = EpisodeResult(
        task_id=task_id, total_steps=len(h),
        cumulative_reward=env.state()["cumulative_reward"],
        total_overflow=sum(sum(s["overflow"]) for s in h),
        total_shortage=sum(sum(s["shortage"]) for s in h),
        total_transfer_cost=sum(sum(sum(r) for r in s.get("action", [[0]])) for s in h),
        overflow_days=sum(1 for s in h if sum(s["overflow"])>0),
        shortage_days=sum(1 for s in h if sum(s["shortage"])>0),
        drought_shortage=sum(sum(s["shortage"]) for s in h if s.get("drought")),
        drought_days=sum(1 for s in h if s.get("drought")),
        agent_name=algo_label, history=h,
    )
    score = grade_fn(ep); progress(1.0)
    stats = (
        f"Score: {score:.4f}  |  Steps: {len(h)}\n"
        f"Overflow days: {ep.overflow_days}  Shortage days: {ep.shortage_days}\n"
        f"Cumulative reward: {ep.cumulative_reward:.2f}"
    )
    return make_fig(h, config.capacities, task_id, algo_label, score), stats, f"**Score: {score:.4f}**"

DESCRIPTION = "## 💧 Reservoir Water Management Environment\nReal-world AI benchmark for water utility operations."

with gr.Blocks(title="Reservoir Water Env") as gradio_ui:
    gr.Markdown(DESCRIPTION)
    with gr.Row():
        with gr.Column(scale=1, min_width=260):
            task_dd  = gr.Dropdown(choices=list(TASKS_UI.keys()), value=list(TASKS_UI.keys())[0], label="Task")
            algo_dd  = gr.Dropdown(choices=ALGO_LABELS, value="Greedy Agent", label="Algorithm")
            api_kb   = gr.Textbox(label="API Key (Gemini)", placeholder="AIzaSy...", type="password", visible=False)
            run_btn  = gr.Button("▶ Run Episode", variant="primary")
        with gr.Column(scale=3):
            score_md = gr.Markdown("Run an episode to see results.")
            stats_bx = gr.Textbox(label="Stats", lines=5, interactive=False)
            result_p = gr.Plot(label="Results")
    algo_dd.change(lambda a: gr.update(visible=a=="Gemini Agent"), algo_dd, api_kb)
    run_btn.click(run_episode_ui, [task_dd, algo_dd, api_kb], [result_p, stats_bx, score_md])

# Ensure root redirects to Gradio UI
@app.get("/")
def read_root():
    return RedirectResponse(url="/ui")

# Mount Gradio
app = gr.mount_gradio_app(app, gradio_ui, path="/ui")


def main(host: str = "0.0.0.0", port: int = 8000):
    import uvicorn
    uvicorn.run(app, host=host, port=port)

if __name__ == "__main__":
    main()
