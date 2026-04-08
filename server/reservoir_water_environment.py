# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
Reservoir Water Environment Implementation for OpenEnv.
"""

from uuid import uuid4

from openenv.core.env_server.interfaces import Environment
from openenv.core.env_server.types import State

try:
    from ..models import ReservoirWaterAction, ReservoirWaterObservation, ReservoirWaterConfig
    from ..reservoir_env.environment import ReservoirEnv
    from ..reservoir_env.models import Action as UnderlyingAction
    from ..reservoir_env.tasks.task1_easy import get_task1_config, TASK_HORIZON as H1, TASK_ID as T1
    from ..reservoir_env.tasks.task2_medium import get_task2_config, TASK_HORIZON as H2, TASK_ID as T2
    from ..reservoir_env.tasks.task3_hard import get_task3_config, TASK_HORIZON as H3, TASK_ID as T3
except ImportError:
    from models import ReservoirWaterAction, ReservoirWaterObservation, ReservoirWaterConfig
    from reservoir_env.environment import ReservoirEnv
    from reservoir_env.models import Action as UnderlyingAction
    from reservoir_env.tasks.task1_easy import get_task1_config, TASK_HORIZON as H1, TASK_ID as T1
    from reservoir_env.tasks.task2_medium import get_task2_config, TASK_HORIZON as H2, TASK_ID as T2
    from reservoir_env.tasks.task3_hard import get_task3_config, TASK_HORIZON as H3, TASK_ID as T3


class ReservoirWaterEnvironment(Environment):
    """
    OpenEnv wrapper for the complex Meta Reservoir Water simulation.
    """

    SUPPORTS_CONCURRENT_SESSIONS: bool = True

    def __init__(self):
        """Initialize the reservoir_water environment."""
        self._state = State(episode_id=str(uuid4()), step_count=0)
        
        # Load a default task config
        cfg = get_task1_config()
        self._core_env = ReservoirEnv(cfg, horizon=H1, task_id=T1)

    def reset(self, config: ReservoirWaterConfig | None = None) -> ReservoirWaterObservation:
        """
        Reset the environment and set up the active task.
        """
        self._state = State(episode_id=str(uuid4()), step_count=0)
        
        task_key = "task1_easy"
        if config is not None:
            if isinstance(config, dict):
                task_key = config.get("task_id", "task1_easy")
            else:
                task_key = getattr(config, "task_id", "task1_easy")

        if task_key == T2:
            cfg = get_task2_config()
            self._core_env = ReservoirEnv(cfg, horizon=H2, task_id=T2)
        elif task_key == T3:
            cfg = get_task3_config()
            self._core_env = ReservoirEnv(cfg, horizon=H3, task_id=T3)
        else: # Default task1_easy
            cfg = get_task1_config()
            self._core_env = ReservoirEnv(cfg, horizon=H1, task_id=T1)
        
        obs = self._core_env.reset()
        
        # Build OpenEnv-compliant observation
        kwargs = obs.model_dump()
        kwargs["done"] = False
        kwargs["reward"] = 0.0
        
        return ReservoirWaterObservation(**kwargs)

    def step(self, action: ReservoirWaterAction) -> ReservoirWaterObservation:
        """
        Execute a step in the environment.
        """
        self._state.step_count += 1
        
        underlying_action = UnderlyingAction(transfers=action.transfers)
        obs, reward, done, info = self._core_env.step(underlying_action)

        kwargs = obs.model_dump()
        kwargs["done"] = done
        kwargs["reward"] = reward.total
        kwargs["metadata"] = info
        
        return ReservoirWaterObservation(**kwargs)

    @property
    def state(self) -> State:
        return self._state
