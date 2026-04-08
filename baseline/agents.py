"""
Three baseline agents for the Reservoir Water Management environment.

All agents implement the callable interface:
    agent_fn(observation: Observation, config: ReservoirConfig) -> Action

Random Agent  — random feasibility-aware transfers.
Greedy Agent  — rule-based: move water from fullest to emptiest reservoirs.
GPT4oAgent    — LLM agent using OpenAI API (requires OPENAI_API_KEY env var) [Replaced with GeminiAgent].
"""

from __future__ import annotations

import json
import os
from typing import List

import numpy as np

from reservoir_env.config import ReservoirConfig
from reservoir_env.models import Action, Observation


# ─────────────────────────────────────────────────────────────────────────────
# Random Agent
# ─────────────────────────────────────────────────────────────────────────────

class RandomAgent:
    """
    Samples random transfer amounts and clips to feasibility.

    For each (i→j) pair, samples Uniform(0, min(storage_i, max_transfer)).
    Then proportionally scales rows to satisfy the source constraint.
    """

    def __init__(self, seed: int = 0) -> None:
        self._rng = np.random.default_rng(seed)

    def __call__(self, obs: Observation, config: ReservoirConfig) -> Action:
        n = config.n_reservoirs
        s = np.array(obs.storage)
        A = np.zeros((n, n))

        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                A[i, j] = self._rng.uniform(
                    0, min(s[i], config.max_transfer_per_pair)
                )
            # Scale row so total outflow ≤ storage
            if A[i].sum() > s[i] and A[i].sum() > 0:
                A[i] *= s[i] / A[i].sum()

        return Action(transfers=A.tolist())

    __name__ = "Random"


# ─────────────────────────────────────────────────────────────────────────────
# Greedy Agent
# ─────────────────────────────────────────────────────────────────────────────

class GreedyAgent:
    """
    Rule-based heuristic agent.

    Strategy:
      1. Identify reservoirs near overflow (storage_pct > 0.85) as *sources*.
      2. Identify reservoirs with low storage (storage_pct < 0.40) as *sinks*.
      3. Transfer from each source to each sink, preferring cheaper pairs.
      4. Amount transferred = min(available_headroom_sink, available_source,
                                  max_transfer_per_pair).
    """

    OVERFLOW_THRESHOLD = 0.90
    SHORTAGE_THRESHOLD = 0.60

    def __call__(self, obs: Observation, config: ReservoirConfig) -> Action:
        n = config.n_reservoirs
        s = np.array(obs.storage)
        C = config.capacities_array
        M = config.cost_matrix_array
        pct = s / C

        A = np.zeros((n, n))
        remaining_source  = s.copy()     # how much reservoir i can still give
        remaining_headroom = C - s       # how much reservoir j can still receive

        # Sort source-sink pairs by transfer cost (cheapest first)
        sources = [i for i in range(n) if pct[i] > self.OVERFLOW_THRESHOLD]
        sinks   = [j for j in range(n) if pct[j] < self.SHORTAGE_THRESHOLD]

        pairs = sorted(
            [(i, j) for i in sources for j in sinks if i != j],
            key=lambda p: M[p[0], p[1]],
        )

        for i, j in pairs:
            amount = min(
                remaining_source[i],
                remaining_headroom[j],
                config.max_transfer_per_pair,
            )
            if amount > 1e-6:
                A[i, j]             = amount
                remaining_source[i]  -= amount
                remaining_headroom[j] -= amount

        return Action(transfers=A.tolist())

    __name__ = "Greedy"


# ─────────────────────────────────────────────────────────────────────────────
# Balance Agent
# ─────────────────────────────────────────────────────────────────────────────

class BalanceAgent:
    """
    Proportional balancing agent.

    Strategy:
      1. Calculate the mean storage percentage across all reservoirs.
      2. Identify reservoirs with storage > mean as sources.
      3. Identify reservoirs with storage < mean as sinks.
      4. Transfer water from sources to sinks proportionally to balance them.
    """

    def __call__(self, obs: Observation, config: ReservoirConfig) -> Action:
        n = config.n_reservoirs
        s = np.array(obs.storage)
        C = config.capacities_array
        pct = s / C
        target_pct = pct.mean()

        A = np.zeros((n, n))
        excess = np.maximum(0, s - target_pct * C)
        deficit = np.maximum(0, target_pct * C - s)

        total_excess = excess.sum()
        total_deficit = deficit.sum()

        if total_excess > 1e-6 and total_deficit > 1e-6:
            for i in range(n):
                if excess[i] > 1e-6:
                    for j in range(n):
                        if deficit[j] > 1e-6:
                            # Transfer proportionally based on how much j needs out of the total deficit
                            amount = min(
                                excess[i] * (deficit[j] / total_deficit),
                                config.max_transfer_per_pair
                            )
                            A[i, j] = amount
        
        # Scale row so total outflow <= storage
        for i in range(n):
            if A[i].sum() > s[i] and A[i].sum() > 0:
                A[i] *= s[i] / A[i].sum()

        return Action(transfers=A.tolist())

    __name__ = "Balance"


# ─────────────────────────────────────────────────────────────────────────────
# Gemini Agent
# ─────────────────────────────────────────────────────────────────────────────

class GeminiAgent:
    """
    LLM-based agent using the Google Gemini API.

    The observation is formatted as a natural-language situation report.
    The model is asked to respond with a JSON transfer matrix.
    Invalid responses fall back to the Greedy agent.
    """

    SYSTEM_PROMPT = """\
You are an AI assistant managing a network of water reservoirs for a municipal utility.
Your job is to decide daily water transfers between reservoirs to:
  - Prevent overflow (water lost above max capacity) — very costly.
  - Meet water demand — mild cost if unmet.
  - Minimize pumping/transfer costs.

You will receive a situation report and must respond with ONLY valid JSON in this format:
{"transfers": [[row0], [row1], ..., [rowN]]}

Where transfers[i][j] = units of water to move FROM reservoir i TO reservoir j.
Rules:
  - transfers[i][i] must be 0 (no self-transfer).
  - transfers[i][j] >= 0.
  - Sum of any row i must not exceed that reservoir's current storage.
  - Do NOT exceed max_transfer_per_pair units on any single pair.

Respond with JSON ONLY. No explanation, no markdown fences.
"""

    def __init__(self, api_key: str | None = None, model: str = "gemini-2.5-flash") -> None:
        self._api_key = api_key or os.environ.get("GEMINI_API_KEY", "")
        self._model   = model
        self._fallback = GreedyAgent()

    def __call__(self, obs: Observation, config: ReservoirConfig) -> Action:
        from google import genai
        
        if not self._api_key:
            return self._fallback(obs, config)

        prompt = self._build_prompt(obs, config)
        try:
            client = genai.Client(api_key=self._api_key)
            resp = client.models.generate_content(
                model=self._model,
                contents=f"{self.SYSTEM_PROMPT}\n\n{prompt}",
                config=genai.types.GenerateContentConfig(
                    temperature=0.0,
                )
            )
            raw = resp.text.strip()
            # If wrapped in markdown fences, remove them
            if raw.startswith("```json"):
                raw = raw[7:]
            if raw.startswith("```"):
                raw = raw[3:]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()
            return self._parse_response(raw, config)
        except Exception as e:
            print(f"[GeminiAgent] API call failed ({e}), falling back to Greedy.")
            return self._fallback(obs, config)

    def _build_prompt(self, obs: Observation, config: ReservoirConfig) -> str:
        n   = config.n_reservoirs
        M   = config.cost_matrix_array
        lines = [obs.to_prompt(), ""]
        lines.append(f"Max transfer per pair: {config.max_transfer_per_pair} units")
        lines.append("Transfer cost matrix M (M[i][j] = cost per unit from i to j):")
        for i in range(n):
            lines.append(f"  Row {i}: {[round(M[i,j],2) for j in range(n)]}")
        lines.append("")
        lines.append("Respond with the optimal transfer JSON now:")
        return "\n".join(lines)

    @staticmethod
    def _parse_response(raw: str, config: ReservoirConfig) -> Action:
        """Parse JSON from LLM response.  Falls back to zeros on error."""
        try:
            import json
            data = json.loads(raw)
            A = np.array(data["transfers"], dtype=float)
            n = config.n_reservoirs
            if A.shape != (n, n):
                raise ValueError(f"Expected ({n},{n}) matrix, got {A.shape}.")
            return Action(transfers=A.tolist())
        except Exception as e:
            print(f"[GeminiAgent] Parse error ({e}), returning zero action. Raw text: {raw}")
            return Action.zeros(config.n_reservoirs)

    __name__ = "Gemini"

