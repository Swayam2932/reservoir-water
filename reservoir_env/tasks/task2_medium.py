# reservoir_env/tasks/task2_medium.py
"""
Task 2 — Medium: Three-Reservoir Seasonal Management (180 days)

The 180-day window covers a dry season (months 1–4) followed by a wet season
(months 5–6) and a high-demand summer (months 4–6).  The agent must learn
to pre-fill reservoirs before the dry season ends and manage transfers during
the wet surplus.
"""
from reservoir_env.config import ReservoirConfig, build_monthly_params

TASK_ID          = "task2_medium"
TASK_NAME        = "Three-Reservoir Seasonal Management"
TASK_DESCRIPTION = (
    "Manage 3 reservoirs over 180 days spanning a dry and wet season. "
    "Pre-fill reservoirs before the dry months, transfer water from surplus "
    "to deficit zones during the wet months, and meet rising summer demand."
)
TASK_HORIZON = 180

def get_task2_config() -> ReservoirConfig:
    _rain_seasonal = {
        1: 0.3, 2: 0.3, 3: 0.4, 4: 0.6,   # dry season
        5: 2.0, 6: 2.8,                     # wet season begins
        7: 1.0, 8: 0.8, 9: 0.6,            # tapering
        10: 0.4, 11: 0.3, 12: 0.3,
    }
    _demand_seasonal = {
        1: 0.9, 2: 0.9, 3: 1.0, 4: 1.3,
        5: 1.6, 6: 1.8,                     # peak demand in summer
        7: 1.5, 8: 1.4, 9: 1.2,
        10: 1.0, 11: 0.9, 12: 0.9,
    }
    return ReservoirConfig(
        n_reservoirs=3,
        capacities=[10.0, 12.0, 8.0],
        transfer_cost_matrix=[
            [0.0, 0.3, 0.8],
            [0.3, 0.0, 0.5],
            [0.8, 0.5, 0.0],
        ],
        penalty_shortage=[1.0, 1.0, 1.0],
        penalty_overflow=[1.0, 1.0, 1.0],
        rain_monthly_params=build_monthly_params(
            [(1.6, 0.5), (1.8, 0.6), (1.2, 0.4)],
            _rain_seasonal,
        ),
        demand_monthly_params=build_monthly_params(
            [(1.5, 0.5), (1.2, 0.4), (1.8, 0.6)],
            _demand_seasonal,
        ),
        initial_storage=[5.0, 6.0, 4.0],
        max_transfer_per_pair=5.0,
        seed=42,
    )
