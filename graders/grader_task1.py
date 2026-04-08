# graders/grader_task1.py
"""
Task 1 grader — Two-Reservoir Balancing.

Score = 0.7 × overflow_score  +  0.3 × shortage_score

overflow_score  = 1 − total_overflow / (horizon × max_capacity)
shortage_score  = 1 − total_shortage / (horizon × expected_daily_demand)

Both are clamped to [0, 1].  Overflow is weighted more heavily because
overflow represents permanent water loss and infrastructure risk.
"""
from reservoir_env.models import EpisodeResult
from graders.base_grader import BaseGrader

_MAX_CAPACITY        = 10.0   # per reservoir
_N_RES               = 2
_EXPECTED_DAILY_DEM  = 1.35   # mean of the two demand distributions


class GraderTask1(BaseGrader):
    def grade(self, result: EpisodeResult) -> float:
        h = result.total_steps
        max_possible_overflow  = h * _MAX_CAPACITY * _N_RES
        max_possible_shortage  = h * _EXPECTED_DAILY_DEM * _N_RES

        overflow_score  = self._clamp(1.0 - result.total_overflow  / max_possible_overflow)
        shortage_score  = self._clamp(1.0 - result.total_shortage  / max_possible_shortage)

        score = 0.7 * overflow_score + 0.3 * shortage_score
        result.grader_score = round(score, 4)
        return result.grader_score


def grade(result: EpisodeResult) -> float:
    return GraderTask1().grade(result)
