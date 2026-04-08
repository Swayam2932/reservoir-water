"""
OpenEnv-compliant Pydantic models for the Reservoir Water Management environment.

All models are fully typed and JSON-serializable, allowing LLM agents to read
observations as structured text and return actions as JSON.
"""

from __future__ import annotations
from typing import Dict, List, Optional
from pydantic import BaseModel, Field, model_validator


class Observation(BaseModel):
    """
    What the agent sees at the start of each step.

    Designed to be self-contained: an LLM agent receiving this as JSON
    has all information needed to make a transfer decision.
    """

    day: int = Field(..., description="Current day of the episode (1-indexed).")
    month: int = Field(..., ge=1, le=12, description="Calendar month (1=Jan … 12=Dec).")

    # Storage state
    storage: List[float] = Field(
        ..., description="Current water volume per reservoir (units)."
    )
    capacity: List[float] = Field(
        ..., description="Maximum capacity per reservoir (units)."
    )
    storage_pct: List[float] = Field(
        ..., description="Storage as fraction of capacity (0.0 = empty, 1.0 = full)."
    )

    # Stochastic context
    recent_rain: List[float] = Field(
        ..., description="Rainfall actually received at the previous step per reservoir."
    )
    forecast_demand: List[float] = Field(
        ..., description="Expected demand this step per reservoir (distribution mean)."
    )

    # Previous step outcomes (reward signal context)
    overflow_last_step: List[float] = Field(
        ..., description="Water lost to overflow at previous step per reservoir."
    )
    shortage_last_step: List[float] = Field(
        ..., description="Unmet demand at previous step per reservoir."
    )

    # Episode meta
    episode_step: int = Field(0, description="How many steps have elapsed.")
    drought_active: bool = Field(
        False, description="True if a drought event is currently affecting the system."
    )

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


class Action(BaseModel):
    """
    Transfer decisions.  transfers[i][j] = units moved from reservoir i to j.

    Constraints (enforced by environment via clipping):
      - transfers[i][j] >= 0
      - transfers[i][i] = 0  (no self-transfer)
      - sum_j transfers[i][j] <= storage[i]  (can't send more than available)
    """

    transfers: List[List[float]] = Field(
        ...,
        description=(
            "n×n transfer matrix. transfers[i][j] = units moved from reservoir i to j. "
            "Diagonal must be 0. Invalid values are clipped to nearest feasible action."
        ),
    )

    @model_validator(mode="after")
    def validate_shape(self) -> "Action":
        n = len(self.transfers)
        for i, row in enumerate(self.transfers):
            if len(row) != n:
                raise ValueError(
                    f"transfers must be a square matrix. "
                    f"Row {i} has {len(row)} elements, expected {n}."
                )
        return self

    @classmethod
    def zeros(cls, n: int) -> "Action":
        """No-op action: transfer nothing."""
        return cls(transfers=[[0.0] * n for _ in range(n)])


class Reward(BaseModel):
    """
    Reward signal after each step.

    total = -(transfer_cost + shortage_cost + overflow_cost)

    The breakdown provides dense signal: the agent can see exactly which
    cost component is driving a poor reward at each step.
    """

    total: float = Field(..., description="Scalar reward (higher = better).")
    transfer_cost: float = Field(
        ..., description="Cost from transfers this step (Σ M_ij · a_ij)."
    )
    shortage_cost: float = Field(
        ..., description="Penalty from unmet demand (Σ P_short_i · shortage_i)."
    )
    overflow_cost: float = Field(
        ..., description="Penalty from overflow (Σ P_over_i · overflow_i)."
    )
    step_info: str = Field(
        ..., description="Human-readable summary of this step's events."
    )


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
