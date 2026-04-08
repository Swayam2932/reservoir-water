import asyncio
import os
import json
import textwrap
from typing import List, Optional

from openai import OpenAI

from reservoir_water.client import ReservoirWaterEnv
from reservoir_water.models import ReservoirWaterAction

IMAGE_NAME = os.getenv("LOCAL_IMAGE_NAME") 
API_KEY = os.getenv("HF_TOKEN") or os.getenv("API_KEY")

API_BASE_URL = os.getenv("API_BASE_URL", "https://router.huggingface.co/v1")
MODEL_NAME = os.getenv("MODEL_NAME", "Qwen/Qwen2.5-72B-Instruct")
TASK_NAME = os.getenv("RESERVOIR_WATER_TASK", "task1_easy")
BENCHMARK = os.getenv("RESERVOIR_WATER_BENCHMARK", "reservoir_water")
MAX_STEPS = 30
TEMPERATURE = 0.0
MAX_TOKENS = 600
SUCCESS_SCORE_THRESHOLD = 0.5  

SYSTEM_PROMPT = textwrap.dedent(
    """
    You are an AI assistant managing a network of water reservoirs for a municipal utility.
    Your job is to decide daily water transfers between reservoirs to:
      - Prevent overflow (water lost above max capacity).
      - Meet water demand (prevent shortage penalties).
      - Minimize pumping/transfer costs.

    You will receive a situation report and must respond with ONLY valid JSON in this format:
    {"transfers": [[row0], [row1], ..., [rowN]]}

    Where transfers[i][j] = units of water to move FROM reservoir i TO reservoir j.
    Rules:
      - transfers[i][i] must be 0 (no self-transfer).
      - transfers[i][j] >= 0.
      - Sum of any row i must not exceed that reservoir's current storage.
      - Do NOT exceed constraints on any single pair.

    Respond with JSON ONLY. No explanation, no markdown fences.
    """
).strip()


def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error: Optional[str]) -> None:
    error_val = error if error else "null"
    done_val = str(done).lower()
    print(
        f"[STEP] step={step} action={action} reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: List[float]) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(f"[END] success={str(success).lower()} steps={steps} score={score:.3f} rewards={rewards_str}", flush=True)


def build_user_prompt(step: int, last_obs: object, last_reward: float) -> str:
    return textwrap.dedent(
        f"""
        {last_obs.to_prompt()}
        
        Last accumulated reward: {last_reward:.2f}
        Determine the safest matrix mathematically. Respond with the optimal transfer JSON now:
        """
    ).strip()


def get_model_message(client: OpenAI, step: int, last_obs: object, last_reward: float) -> list:
    user_prompt = build_user_prompt(step, last_obs, last_reward)
    try:
        completion = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=TEMPERATURE,
            max_tokens=MAX_TOKENS,
            stream=False,
        )
        raw = (completion.choices[0].message.content or "").strip()
        if raw.startswith("```json"):
            raw = raw[7:]
        if raw.startswith("```"):
            raw = raw[3:]
        if raw.endswith("```"):
            raw = raw[:-3]
        
        data = json.loads(raw.strip())
        return data.get("transfers", [])
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        # Fallback to pure ZERO matrix dynamically sized to active environment states
        n = len(last_obs.storage)
        return [[0.0] * n for _ in range(n)]

async def main() -> None:
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    # Create Synchronous OpenEnv Web Client
    if IMAGE_NAME:
        env = ReservoirWaterEnv.from_docker_image(IMAGE_NAME)
    else:
        env = ReservoirWaterEnv(base_url="http://localhost:8000")

    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=TASK_NAME, env=BENCHMARK, model=MODEL_NAME)

    try:
        # Inject standard Config dynamically
        result = await env.reset(config={"task_id": TASK_NAME})
        last_obs = result.observation
        last_reward = 0.0

        for step in range(1, MAX_STEPS + 1):
            if result.done:
                break

            transfers_matrix = get_model_message(client, step, last_obs, last_reward)
            action_payload = ReservoirWaterAction(transfers=transfers_matrix)
            
            error = None
            try:
                result = await env.step(action_payload)
            except Exception as e:
                error = str(e)
            
            obs = getattr(result, "observation", last_obs)
            reward = getattr(result, "reward", 0.0) or 0.0
            done = getattr(result, "done", True)

            rewards.append(reward)
            steps_taken = step
            last_obs = obs
            last_reward = reward

            action_str = json.dumps({"transfers": transfers_matrix}).replace(" ", "")
            log_step(step=step, action=action_str, reward=reward, done=done, error=error)

            if done or error:
                break

        total_reward = sum(rewards)
        # Normalize negative costs smoothly
        # i.e., -100 penalty = 0.90 Score, -1500 penalty -> 0.0 
        score = max(0.0, min(1.0, 1.0 + (total_reward / 1000.0)))
        success = score >= SUCCESS_SCORE_THRESHOLD

    finally:
        try:
            await env.close()
        except Exception as e:
            print(f"[DEBUG] env.close() error: {e}", flush=True)
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)


if __name__ == "__main__":
    asyncio.run(main())
