"""
Baseline inference script — runs all 3 tasks with Random and Greedy agents.

For GPT-4o, set the OPENAI_API_KEY environment variable before running:
    export OPENAI_API_KEY=sk-...
    python baseline/baseline_agent.py

Output: a reproducible score table printed to stdout.
"""

import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from reservoir_env.environment import ReservoirEnv
from reservoir_env.tasks.task1_easy   import get_task1_config, TASK_HORIZON as H1, TASK_ID as T1
from reservoir_env.tasks.task2_medium import get_task2_config, TASK_HORIZON as H2, TASK_ID as T2
from reservoir_env.tasks.task3_hard   import get_task3_config, TASK_HORIZON as H3, TASK_ID as T3
from graders.grader_task1 import grade as grade1
from graders.grader_task2 import grade as grade2
from graders.grader_task3 import grade as grade3
from baseline.agents import RandomAgent, GreedyAgent, BalanceAgent, GPT4oAgent

TASKS = [
    (T1, get_task1_config, H1, grade1, "Task 1 — Easy   (2 res, 30 days)"),
    (T2, get_task2_config, H2, grade2, "Task 2 — Medium  (3 res, 180 days)"),
    (T3, get_task3_config, H3, grade3, "Task 3 — Hard    (5 res, 365 days + drought)"),
]

N_RUNS = 3   # average over multiple seeds for reproducibility


def evaluate_agent(agent, task_id, config_fn, horizon, grade_fn, n_runs=N_RUNS):
    scores = []
    for seed in range(n_runs):
        cfg        = config_fn()
        cfg.seed   = seed
        env        = ReservoirEnv(cfg, horizon=horizon, task_id=task_id)
        result     = env.run_episode(agent)
        score      = grade_fn(result)
        scores.append(score)
    mean = sum(scores) / len(scores)
    return mean, scores


def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")

    agents = [
        ("Random", RandomAgent(seed=99)),
        ("Greedy", GreedyAgent()),
        ("Balance", BalanceAgent()),
    ]
    if api_key:
        agents.append(("GPT-4o", GPT4oAgent(api_key=api_key)))
    else:
        print("ℹ  OPENAI_API_KEY not set — skipping GPT-4o baseline.\n")

    # Print header
    col_w = 14
    header_agents = "".join(f"{name:>{col_w}}" for name, _ in agents)
    print("=" * (30 + col_w * len(agents)))
    print(f"{'Task':<30}" + header_agents)
    print("=" * (30 + col_w * len(agents)))

    for task_id, config_fn, horizon, grade_fn, label in TASKS:
        row = f"{label:<30}"
        for name, agent in agents:
            mean, scores = evaluate_agent(agent, task_id, config_fn, horizon, grade_fn)
            row += f"{mean:>{col_w}.4f}"
        print(row)

    print("=" * (30 + col_w * len(agents)))
    print(f"\nScores are averaged over {N_RUNS} random seeds.")
    print("Range: 0.0 (worst) → 1.0 (perfect).")


if __name__ == "__main__":
    main()
