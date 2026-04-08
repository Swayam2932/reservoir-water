# graders/grader_task3.py
"""
Task 3 grader — Five-Reservoir Annual Operations with Drought.

Score = 0.3 × overflow_score
      + 0.3 × shortage_score        (non-drought days)
      + 0.4 × drought_survival_score

drought_survival_score = 1 − shortage_during_drought / max_possible_drought_shortage

The 40% weight on drought survival rewards agents that think ahead and build
strategic reserves — the defining challenge of this task.
"""
from reservoir_env.models import EpisodeResult
from graders.base_grader import BaseGrader

_N_RES              = 5
_EXPECTED_DAILY_DEM = 1.5   # rough mean across all reservoirs and months


class GraderTask3(BaseGrader):
    def grade(self, result: EpisodeResult) -> float:
        h = result.total_steps

        # Base scores
        overflow_rate  = result.overflow_days / h if h > 0 else 0.0
        shortage_rate  = result.shortage_days / h if h > 0 else 0.0
        overflow_score = self._clamp(1.0 - overflow_rate)
        shortage_score = self._clamp(1.0 - shortage_rate)

        # Drought survival score
        if result.drought_days > 0 and result.drought_shortage is not None:
            max_drought_shortage = result.drought_days * _EXPECTED_DAILY_DEM * _N_RES
            drought_survival = self._clamp(
                1.0 - result.drought_shortage / max_drought_shortage
            )
        else:
            drought_survival = 1.0   # no drought configured → full score

        score = (
            0.3 * overflow_score
            + 0.3 * shortage_score
            + 0.4 * drought_survival
        )
        result.grader_score = round(score, 4)
        return result.grader_score


def grade(result: EpisodeResult) -> float:
    return GraderTask3().grade(result)
