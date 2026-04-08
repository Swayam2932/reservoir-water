# graders/base_grader.py
"""Base grader interface."""
from abc import ABC, abstractmethod
from reservoir_env.models import EpisodeResult

class BaseGrader(ABC):
    @abstractmethod
    def grade(self, result: EpisodeResult) -> float:
        """Return a score in [0.0, 1.0]."""
        ...

    def _clamp(self, x: float) -> float:
        return max(0.0, min(1.0, x))
