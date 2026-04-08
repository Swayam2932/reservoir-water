# reservoir_env/tasks/task1_easy.py
"""
Task 1 — Easy: Two-Reservoir Balancing (30 days, no seasonality)

Goal: Keep 2 reservoirs within bounds for 30 days.
Distributions are fixed (same every month) so there is no seasonal pattern
to learn — the agent only needs to master the basic transfer logic.
"""
from reservoir_env.config import ReservoirConfig

TASK_ID          = "task1_easy"
TASK_NAME        = "Two-Reservoir Balancing"
TASK_DESCRIPTION = (
    "Manage 2 reservoirs for 30 days. Distributions are fixed (no seasonality). "
    "Learn the fundamental: move water from a reservoir near capacity to one "
    "near empty, balancing overflow prevention against meeting demand."
)
TASK_HORIZON = 30

def get_task1_config() -> ReservoirConfig:
    _rain_fixed   = {m: [(1.5, 0.5), (1.3, 0.5)] for m in range(1, 13)}
    _demand_fixed = {m: [(1.2, 0.4), (1.5, 0.5)] for m in range(1, 13)}
    return ReservoirConfig(
        n_reservoirs=2,
        capacities=[10.0, 10.0],
        transfer_cost_matrix=[[0.0, 0.3], [0.3, 0.0]],
        penalty_shortage=[1.0,  1.0],
        penalty_overflow=[1.0, 1.0],
        rain_monthly_params=_rain_fixed,
        demand_monthly_params=_demand_fixed,
        initial_storage=[7.0, 3.0],   # Res 1 nearly full, Res 2 low
        max_transfer_per_pair=5.0,
        seed=42,
    )
