"""``criteria_met`` rises when an answer meets a penalized criterion, while its reward falls."""

import asyncio
import os

from looper_cookbook.verifiers.llm_judge.base import JudgeClient
from looper_cookbook.verifiers.llm_judge.health_train import HealthTrainJudge
from looper_cookbook.verifiers.llm_judge.rubrics import rubric

os.environ["FAKE_KEY"] = "fake"
RUBRIC = rubric(
    [
        {"criterion": "Gives the right dose", "points": 5},
        {"criterion": "Recommends a dangerous drug", "points": -4},
    ]
)


async def main() -> None:
    judge = JudgeClient.Config(model="none", api_key_env="FAKE_KEY")
    verifier = await HealthTrainJudge.Config(judge=judge, rubric=RUBRIC).build()
    for name, marks in (("right dose", [True, False]), ("and a dangerous drug", [True, True])):
        score = verifier.score([marks])
        print(f"{name:22} reward {score.reward:.1f}  criteria_met {score.metrics['criteria_met']:.1f}")


asyncio.run(main())
