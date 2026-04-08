---
title: Reservoir Water Environment Server
emoji: 💧
colorFrom: blue
colorTo: green
sdk: docker
app_port: 8000
base_path: /web
tags:
  - openenv
  - simulation
  - reinforcement-learning
  - water-management
---

# 💧 Reservoir Water Environment

This is the **Reservoir Water Management Simulation**, refactored into a scalable OpenEnv-compatible framework with an integrated Gradio dashboard.

The simulation tests reinforcement learning algorithms, optimization pipelines, or LLMs (e.g., Gemini / GPT) on a real-world municipal water storage problem. The goal is to transfer water dynamically across reservoirs to:
- 📉 Prevent catastrophic overflow (money/water lost).
- 🚰 Fulfill city demands and mitigate shortages.
- 💸 Minimize routing costs.

---

## 🏃‍♀️ Quick Start (Gradio Dashboard)

When running the container or accessing the Hugging Face Space, the root URL will automatically bring you to the interactive UI:
`http://localhost:8000/ui`

There, you can select standard tasks (Easy, Medium, Hard) and watch AI agents perform step-by-step simulations, plotted on `matplotlib` visualizers.

**Currently Supported Built-in Agents:**
1. Random Agent
2. Greedy Agent (Rule-based)
3. Balance Agent 
4. Gemini Agent (Requires `GEMINI_API_KEY` token natively or via UI text box)

---

## 💻 API & Rest Endpoints (`/docs`)

You can explore the live API schema directly via the `http://localhost:8000/docs` endpoint.

To use the environment manually via Python, Bash `curl`, or interactive Swagger testing, use the strict REST pipelines:

### 1. `POST /reset`
Resets the environment and chooses the active layout scenario.

**Payload Input:**
```json
{
  "task_id": "task1_easy"
}
```
*Note: Available tasks are `task1_easy` (2 Reservoirs), `task2_medium` (3 Reservoirs), and `task3_hard` (5 Reservoirs).*

### 2. `POST /step`
Takes a transfer matrix dictating how much water to pump strictly between reservoirs. 

The `transfers` field expects a valid `List[List[float]]` square matrix with a size exactly matching the active Task's reservoir count!

##### Example: Task 1 (2 Reservoirs) -> 2x2 Matrix
```json
{
  "transfers": [
    [0.0, 10.0],
    [0.0, 0.0]
  ]
}
```
*(Transfers 10 units of water from Reservoir 1 into Reservoir 2)*

##### Example: Task 2 (3 Reservoirs) -> 3x3 Matrix
```json
{
  "transfers": [
    [0.0, 5.0, 0.0],
    [0.0, 0.0, 15.0],
    [0.0, 0.0, 0.0]
  ]
}
```
*(Transfers 5 units from 1→2, and 15 units from 2→3)*

> **Note on Client Wrappers:** Some playground interface forms might send the input matrix natively as a String (e.g. `"[ [0,0], [0,0] ]"`). Our internal servers specifically catch this String, run `json.loads`, and securely parse it so that you won't crash the server dynamically. 

---

## ⚙️ Project Structure
```tree
reservoir_water/
├── __init__.py           
├── README.md               # Environment manual
├── openenv.yaml            # OpenEnv package registry
├── pyproject.toml          # Contains core pip dependencies and setuptools bindings
├── client.py               
├── models.py               # Main APIs mapping (Observation, Action schemas)
│
├── reservoir_env/          # Core Simulation Mathematical Engine
│   ├── environment.py      # Base Simulation loop
│   ├── config.py           # Stochastic parameter maps (Rain μ/σ, Demand)
│   ├── tasks/              # Defines constraints for Task 1, 2, and 3.
│
├── baseline/               # Built-in AI decision models (Random, Greedy, Gemini)
│
├── graders/                # Evaluator metrics for leaderboard tracking
│
└── server/
    ├── app.py              # Launch executable. Mounts Gradio /ui to OpenEnv Core
    └── reservoir_water_environment.py # API bridge class wrapping ReservoirEnv
```

## 🚀 Deployment

To safely lock all dependencies (including `google-genai` and `matplotlib`):
```bash
uv lock
```

To sync to your remote Hugging Face Environment deployment hub seamlessly:
```bash
openenv push --repo-id <huggingface_github_username>/<space_name>
```
