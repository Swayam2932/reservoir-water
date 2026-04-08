"""
ReservoirEnv — OpenEnv-compliant multi-reservoir water management environment.

Interface:
    env.reset()         → Observation
    env.step(action)    → (Observation, Reward, done: bool, info: dict)
    env.state()         → dict  (full internal state, used by graders)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from reservoir_env.config import ReservoirConfig, DEFAULT_CONFIG
from reservoir_env.models import Action, EpisodeResult, Observation, Reward
from reservoir_env.stochastic import StochasticSampler


class ReservoirEnv:
    """
    Multi-reservoir water management environment.

    Physical model per step
    -----------------------
    1.  Agent observes storage S_t.
    2.  Agent selects transfer matrix A_t  (water moved between reservoirs).
    3.  Intermediate storage:
            s̃_i = s_i − Σ_j a_{ij}  +  Σ_k a_{ki}
    4.  Stochastic events: rainfall R_i and demand D_i are sampled.
    5.  Raw next storage:
            ȳ_i = s̃_i + R_i − D_i
    6.  Physical clamping:
            shortage_i = max(0, −ȳ_i)          (unmet demand)
            overflow_i = max(0, ȳ_i − C_i)     (excess beyond capacity)
            s_{i,t+1}  = clip(ȳ_i, 0, C_i)
    7.  Reward:
            r_t = −Σ_{i,j} M_{ij}·a_{ij}       (transfer cost)
                 −Σ_i P^short_i · shortage_i    (shortage penalty)
                 −Σ_i P^over_i  · overflow_i    (overflow penalty, 10× shortage)
    """

    metadata = {
        "render_modes": ["none"],
        "openenv_version": "1.0",
    }

    def __init__(
        self,
        config: ReservoirConfig = DEFAULT_CONFIG,
        horizon: int = 30,
        task_id: str = "custom",
    ) -> None:
        self.config   = config
        self.horizon  = horizon
        self.task_id  = task_id

        self._rng      = np.random.default_rng(config.seed)
        self._sampler  = StochasticSampler(config, self._rng)

        # Internal state (initialized by reset)
        self._storage: np.ndarray      = np.zeros(config.n_reservoirs)
        self._day: int                 = 1
        self._cumulative_reward: float = 0.0
        self._history: List[Dict]      = []

        # Last-step observables (shown in next observation)
        self._last_rain:     np.ndarray = np.zeros(config.n_reservoirs)
        self._last_overflow: np.ndarray = np.zeros(config.n_reservoirs)
        self._last_shortage: np.ndarray = np.zeros(config.n_reservoirs)

        self.reset()

    # ─────────────────────────────────────────────────────────────────────────
    # OpenEnv interface
    # ─────────────────────────────────────────────────────────────────────────

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Reset the environment and return the initial observation."""
        if seed is not None:
            self._rng = np.random.default_rng(seed)
            self._sampler = StochasticSampler(self.config, self._rng)

        init = self.config.initial_storage or self.config.default_initial_storage()
        self._storage           = np.array(init, dtype=float)
        self._day               = 1
        self._cumulative_reward = 0.0
        self._history           = []
        self._last_rain         = np.zeros(self.config.n_reservoirs)
        self._last_overflow     = np.zeros(self.config.n_reservoirs)
        self._last_shortage     = np.zeros(self.config.n_reservoirs)
        return self._build_observation()

    def step(
        self, action: Action
    ) -> Tuple[Observation, Reward, bool, Dict[str, Any]]:
        """
        Execute one step in the environment.

        Args:
            action: Action with an n×n transfer matrix.  Invalid values are
                    clipped to the nearest feasible action (no hard rejection).

        Returns:
            observation: New system state.
            reward:      Structured reward with cost breakdown.
            done:        True when episode horizon is reached.
            info:        Diagnostic dictionary (rain, demand, overflow, etc.).
        """
        # 1. Parse and clip action to feasibility
        A = self._clip_action(np.array(action.transfers, dtype=float))

        # 2. Intermediate storage after transfers
        outflow = A.sum(axis=1)                      # total leaving each reservoir
        inflow  = A.sum(axis=0)                      # total entering each reservoir
        s_tilde = self._storage - outflow + inflow   # shape (n,)

        # 3. Sample stochastic events (month-aware, drought-aware)
        month = self._day_to_month(self._day)
        drought = self.config.is_drought_day(self._day)
        rain   = self._sampler.sample_rain(
            month, drought_scale=self.config.drought_rain_scale if drought else 1.0
        )
        demand = self._sampler.sample_demand(
            month, drought_scale=self.config.drought_demand_scale if drought else 1.0
        )

        # 4. Raw next storage before clamping
        s_raw = s_tilde + rain - demand              # shape (n,)

        # 5. Overflow and shortage
        C        = self.config.capacities_array
        overflow = np.maximum(0.0, s_raw - C)
        shortage = np.maximum(0.0, -s_raw)           # > 0 when s_raw < 0

        # 6. Clamp to physical bounds
        self._storage = np.clip(s_raw, 0.0, C)

        # 7. Reward components
        transfer_cost = float(np.sum(self.config.cost_matrix_array * A))
        shortage_cost = float(shortage @ self.config.penalty_shortage_array)
        overflow_cost = float(overflow @ self.config.penalty_overflow_array)
        total_reward  = -(transfer_cost + shortage_cost + overflow_cost)
        self._cumulative_reward += total_reward

        # 8. Build reward object
        day_str = f"Day {self._day} (month {month}{'  ⚠ DROUGHT' if drought else ''})"
        reward = Reward(
            total         = total_reward,
            transfer_cost = transfer_cost,
            shortage_cost = shortage_cost,
            overflow_cost = overflow_cost,
            step_info     = (
                f"{day_str} | "
                f"rain={rain.round(2).tolist()} | "
                f"demand={demand.round(2).tolist()} | "
                f"overflow={overflow.round(2).tolist()} | "
                f"shortage={shortage.round(2).tolist()}"
            ),
        )

        # 9. Store in history (used by graders)
        self._history.append({
            "day":         self._day,
            "month":       month,
            "storage":     self._storage.copy(),
            "action":      A.copy(),
            "rain":        rain.copy(),
            "demand":      demand.copy(),
            "overflow":    overflow.copy(),
            "shortage":    shortage.copy(),
            "reward":      total_reward,
            "drought":     drought,
        })

        # 10. Update observables for next step
        self._last_rain     = rain
        self._last_overflow = overflow
        self._last_shortage = shortage
        self._day          += 1

        done = self._day > self.horizon
        obs  = self._build_observation()

        info = {
            "rain":                 rain.tolist(),
            "demand":               demand.tolist(),
            "overflow":             overflow.tolist(),
            "shortage":             shortage.tolist(),
            "clipped_action":       A.tolist(),
            "intermediate_storage": s_tilde.tolist(),
            "cumulative_reward":    self._cumulative_reward,
            "step":                 self._day - 1,
            "month":                month,
            "drought_active":       drought,
        }
        return obs, reward, done, info

    def state(self) -> Dict[str, Any]:
        """
        Full internal state of the environment.
        Used by graders, loggers, and debugging tools.
        """
        return {
            "task_id":            self.task_id,
            "day":                self._day,
            "horizon":            self.horizon,
            "storage":            self._storage.tolist(),
            "capacities":         self.config.capacities,
            "n_reservoirs":       self.config.n_reservoirs,
            "cumulative_reward":  self._cumulative_reward,
            "history_length":     len(self._history),
            "history":            self._history,
            "config_seed":        self.config.seed,
        }

    # ─────────────────────────────────────────────────────────────────────────
    # Private helpers
    # ─────────────────────────────────────────────────────────────────────────

    def _build_observation(self) -> Observation:
        month = self._day_to_month(self._day)
        C     = self.config.capacities_array
        return Observation(
            day                = self._day,
            month              = month,
            storage            = self._storage.tolist(),
            capacity           = C.tolist(),
            storage_pct        = (self._storage / C).tolist(),
            recent_rain        = self._last_rain.tolist(),
            forecast_demand    = self._sampler.expected_demand(month).tolist(),
            overflow_last_step = self._last_overflow.tolist(),
            shortage_last_step = self._last_shortage.tolist(),
            episode_step       = self._day - 1,
            drought_active     = self.config.is_drought_day(self._day),
        )

    def _clip_action(self, A: np.ndarray) -> np.ndarray:
        """
        Clip transfer matrix A to the nearest feasible action.

        Feasibility rules applied in order:
          1. Zero out diagonal (no self-transfers).
          2. Zero out negatives.
          3. For each source i: if total outflow exceeds storage,
             scale all outflows from i proportionally.
          4. For each destination j: if inflow would overfill (before stochastic),
             scale all inflows proportionally.
          5. Clip each element to [0, max_transfer_per_pair].
        """
        n = self.config.n_reservoirs
        np.fill_diagonal(A, 0.0)
        A = np.clip(A, 0.0, self.config.max_transfer_per_pair)

        C = self.config.capacities_array

        # Rule 3: source constraint
        for i in range(n):
            total_out = A[i].sum()
            if total_out > self._storage[i] and total_out > 0:
                A[i] *= self._storage[i] / total_out

        # Rule 4: destination capacity constraint (conservative pre-check)
        for j in range(n):
            total_in = A[:, j].sum()
            headroom = C[j] - self._storage[j]   # space available in j
            if total_in > headroom and total_in > 0:
                A[:, j] *= headroom / total_in

        return A

    @staticmethod
    def _day_to_month(day: int) -> int:
        """Map episode day (1-indexed) to calendar month (1–12)."""
        # Each month ≈ 30 days; day 1-30 → month 1, day 31-60 → month 2, etc.
        return ((day - 1) // 30) % 12 + 1

    # ─────────────────────────────────────────────────────────────────────────
    # Convenience: run a full episode with an agent callable
    # ─────────────────────────────────────────────────────────────────────────

    def run_episode(self, agent_fn, verbose: bool = False) -> EpisodeResult:
        """
        Run a complete episode using agent_fn(observation, config) → Action.

        Returns an EpisodeResult suitable for grading.
        """
        obs   = self.reset()
        done  = False
        total_overflow = 0.0
        total_shortage = 0.0
        total_transfer = 0.0
        overflow_days  = 0
        shortage_days  = 0

        while not done:
            action          = agent_fn(obs, self.config)
            obs, rew, done, info = self.step(action)

            step_overflow = sum(info["overflow"])
            step_shortage = sum(info["shortage"])
            total_overflow += step_overflow
            total_shortage += step_shortage
            total_transfer += rew.transfer_cost
            if step_overflow > 0:
                overflow_days += 1
            if step_shortage > 0:
                shortage_days += 1
            if verbose:
                print(rew.step_info)

        # Drought-specific stats
        drought_shortage = sum(
            sum(h["shortage"]) for h in self._history if h["drought"]
        )
        drought_days = sum(1 for h in self._history if h["drought"])

        return EpisodeResult(
            task_id            = self.task_id,
            total_steps        = len(self._history),
            cumulative_reward  = self._cumulative_reward,
            total_overflow     = total_overflow,
            total_shortage     = total_shortage,
            total_transfer_cost= total_transfer,
            overflow_days      = overflow_days,
            shortage_days      = shortage_days,
            drought_shortage   = drought_shortage if drought_days > 0 else None,
            drought_days       = drought_days,
            agent_name         = getattr(agent_fn, "__name__", str(agent_fn)),
            history            = self._history.copy(),
        )
