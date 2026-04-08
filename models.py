# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

"""
OpenEnv-compliant Pydantic models for the Reservoir Water Management environment.
"""

from __future__ import annotations
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, model_validator
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, model_validator, field_validator
from typing import Dict, List, Optional, Literal
from pydantic import BaseModel, Field, model_validator, field_validator
from openenv.core.env_server.types import Action, Observation

class ReservoirWaterConfig(BaseModel):
    task_id: Literal["task1_easy", "task2_medium", "task3_hard"] = Field(
        default="task1_easy",
        description="Select the environment task layout. Dictates the number of reservoirs and days."
    )
    
class ReservoirWaterObservation(Observation):
    """
    What the agent sees at the start of each step.
    Designed to be self-contained: an LLM agent receiving this as JSON
    has all information needed to make a transfer decision.
    """

    day: int = Field(..., description="Current day of the episode (1-indexed).")
    month: int = Field(..., ge=1, le=12, description="Calendar month (1=Jan … 12=Dec).")

    # Storage state
    storage: List[float] = Field(..., description="Current water volume per reservoir (units).")
    capacity: List[float] = Field(..., description="Maximum capacity per reservoir (units).")
    storage_pct: List[float] = Field(..., description="Storage as fraction of capacity (0.0 = empty, 1.0 = full).")

    # Stochastic context
    recent_rain: List[float] = Field(..., description="Rainfall actually received at the previous step per reservoir.")
    forecast_demand: List[float] = Field(..., description="Expected demand this step per reservoir (distribution mean).")

    # Previous step outcomes (reward signal context)
    overflow_last_step: List[float] = Field(..., description="Water lost to overflow at previous step per reservoir.")
    shortage_last_step: List[float] = Field(..., description="Unmet demand at previous step per reservoir.")

    # Episode meta
    episode_step: int = Field(0, description="How many steps have elapsed.")
    drought_active: bool = Field(False, description="True if a drought event is currently affecting the system.")

    def to_prompt(self) -> str:
        """Format observation as a natural-language prompt for LLM agents."""
        n = len(self.storage)
        lines = [
            f"=== Water Utility Status — Day {self.day} (Month {self.month}) ===",
            "",
        ]
        if self.drought_active:
            lines += ["⚠️  DROUGHT ACTIVE: Rainfall is severely reduced. Conserve water.\n"]

        lines.append("Reservoir status:")
        for i in range(n):
            bar_pct = self.storage_pct[i]
            status = "🔴 CRITICAL" if bar_pct > 0.92 else ("🟡 LOW" if bar_pct < 0.20 else "🟢 OK")
            lines.append(
                f"  Reservoir {i+1}: {self.storage[i]:.2f} / {self.capacity[i]:.1f} units"
                f"  ({bar_pct*100:.0f}%)  {status}"
            )

        lines += [
            "",
            "Last step outcomes:",
            f"  Rain received : {[round(r,2) for r in self.recent_rain]}",
            f"  Overflow      : {[round(o,2) for o in self.overflow_last_step]}",
            f"  Shortage      : {[round(s,2) for s in self.shortage_last_step]}",
            "",
            f"Expected demand today: {[round(d,2) for d in self.forecast_demand]}",
        ]
        return "\n".join(lines)


class ReservoirWaterAction(Action):
    """
    Transfer decisions.  transfers[i][j] = units moved from reservoir i to j.
    """

    transfers: List[List[float]] = Field(
        default=[[0.0, 0.0], [0.0, 0.0]],
        description=(
            "n×n transfer matrix. transfers[i][j] = units moved from reservoir i to j. "
            "Diagonal must be 0. Invalid values are clipped to nearest feasible action."
        ),
        json_schema_extra={
            "examples": [[[0.0, 0.0], [0.0, 0.0]]]
        }
    )

    @field_validator("transfers", mode="before")
    @classmethod
    def parse_transfers(cls, v):
        if isinstance(v, str):
            import json
            try:
                return json.loads(v)
            except json.JSONDecodeError:
                raise ValueError("transfers string must be a valid JSON list of lists")
        return v

    @model_validator(mode="after")
    def validate_shape(self) -> "ReservoirWaterAction":
        n = len(self.transfers)
        for i, row in enumerate(self.transfers):
            if len(row) != n:
                raise ValueError(
                    f"transfers must be a square matrix. "
                    f"Row {i} has {len(row)} elements, expected {n}."
                )
        return self

    @classmethod
    def zeros(cls, n: int) -> "ReservoirWaterAction":
        """No-op action: transfer nothing."""
        return cls(transfers=[[0.0] * n for _ in range(n)])


class Reward(BaseModel):
    """Reward signal after each step."""
    total: float = Field(..., description="Scalar reward (higher = better).")
    transfer_cost: float = Field(..., description="Cost from transfers this step.")
    shortage_cost: float = Field(..., description="Penalty from unmet demand.")
    overflow_cost: float = Field(..., description="Penalty from overflow.")
    step_info: str = Field(..., description="Human-readable summary of this step's events.")


class EpisodeResult(BaseModel):
    """Summary of a completed episode, used by graders."""
    task_id: str
    total_steps: int
    cumulative_reward: float
    total_overflow: float
    total_shortage: float
    total_transfer_cost: float
    overflow_days: int
    shortage_days: int
    drought_shortage: Optional[float] = None
    drought_days: int = 0
    grader_score: float = 0.0
    agent_name: str = "unknown"
    history: List[Dict] = Field(default_factory=list)
