# reservoir_env/tasks/task3_hard.py
"""
Task 3 — Hard: Five-Reservoir Annual Operations with Drought (365 days)

Full 12-month seasonal cycle with heterogeneous reservoirs.
A sudden drought from day 200 to day 230 cuts rainfall by 90% and increases
demand by 50%.  A well-performing agent must build strategic reserves in the
weeks before day 200 to survive the drought without critical shortages.
"""
from reservoir_env.config import ReservoirConfig, build_monthly_params

TASK_ID          = "task3_hard"
TASK_NAME        = "Five-Reservoir Annual Operations with Drought"
TASK_DESCRIPTION = (
    "Manage 5 reservoirs over a full year (365 days) with 12-month seasonal "
    "distributions and heterogeneous costs. A drought event on days 200–230 "
    "cuts rain to 10% of normal and raises demand by 50%. "
    "Agents must anticipate the drought and build reserves proactively."
)
TASK_HORIZON = 365

def get_task3_config() -> ReservoirConfig:
    _rain_seasonal = {
        1: 0.4, 2: 0.5, 3: 0.8, 4: 1.2,
        5: 2.0, 6: 2.5, 7: 2.3, 8: 1.8,
        9: 1.2, 10: 0.7, 11: 0.5, 12: 0.4,
    }
    _demand_seasonal = {
        1: 1.0, 2: 1.0, 3: 1.1, 4: 1.3,
        5: 1.5, 6: 1.6, 7: 1.5, 8: 1.4,
        9: 1.2, 10: 1.0, 11: 0.9, 12: 0.9,
    }
    # 5 reservoirs with heterogeneous capacities and costs
    base_rain   = [(1.6, 0.5), (1.8, 0.6), (1.2, 0.4), (1.7, 0.5), (1.5, 0.4)]
    base_demand = [(1.5, 0.5), (1.2, 0.4), (1.8, 0.6), (1.0, 0.4), (2.0, 0.7)]
    cost_matrix = [
        [0.0, 0.3, 0.8, 0.6, 1.0],
        [0.3, 0.0, 0.5, 0.4, 0.9],
        [0.8, 0.5, 0.0, 0.3, 0.7],
        [0.6, 0.4, 0.3, 0.0, 0.5],
        [1.0, 0.9, 0.7, 0.5, 0.0],
    ]
    return ReservoirConfig(
        n_reservoirs=5,
        capacities=[10.0, 12.0, 8.0, 15.0, 10.0],
        transfer_cost_matrix=cost_matrix,
        penalty_shortage=[1.0, 1.0, 2.0, 1.0, 2.0],   # Res 3 & 5: critical supply
        penalty_overflow=[1.0, 1.0, 2.0, 1.0, 2.0],
        rain_monthly_params=build_monthly_params(base_rain,   _rain_seasonal),
        demand_monthly_params=build_monthly_params(base_demand, _demand_seasonal),
        initial_storage=[5.0, 6.0, 4.0, 7.5, 5.0],
        max_transfer_per_pair=5.0,
        seed=42,
        drought_start_day=200,
        drought_end_day=230,
        drought_rain_scale=0.1,
        drought_demand_scale=1.5,
    )
