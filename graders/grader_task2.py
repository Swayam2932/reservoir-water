# graders/grader_task2.py
"""
Task 2 grader — Three-Reservoir Seasonal Management.

Score = 0.5 × overflow_score  +  0.5 × shortage_score

Uses *rate* metrics (fraction of days with any event) rather than absolute
totals, making the score comparable across different episode lengths.
"""
from reservoir_env.models import EpisodeResult
from graders.base_grader import BaseGrader


class GraderTask2(BaseGrader):
    def grade(self, result: EpisodeResult) -> float:
        h = result.total_steps
        overflow_rate  = result.overflow_days / h if h > 0 else 0.0
        shortage_rate  = result.shortage_days / h if h > 0 else 0.0

        overflow_score = self._clamp(1.0 - overflow_rate)
        shortage_score = self._clamp(1.0 - shortage_rate)

        score = 0.5 * overflow_score + 0.5 * shortage_score
        result.grader_score = round(score, 4)
        return result.grader_score


def grade(result: EpisodeResult) -> float:
    return GraderTask2().grade(result)
