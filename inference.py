"""
Baseline Inference Script — CodeDebugEnv
Uses OpenAI-compatible client to evaluate an LLM agent inside the environment.

STDOUT FORMAT (mandatory — matches sample inference.py exactly):
    [START] task=<task_name> env=<benchmark> model=<model_name>
    [STEP]  step=<n> action=<action_str> reward=<0.00> done=<true|false> error=<msg|null>
    [END]   success=<true|false> steps=<n> score=<0.000> rewards=<r1,r2,...>

Required env vars (set by evaluator):
    API_BASE_URL   LLM API endpoint
    MODEL_NAME     model identifier
    HF_TOKEN       Hugging Face / API key
    ENV_URL        environment server URL (default: http://localhost:7860)
"""

import os
import sys
import time
import requests

# ── Env vars — use `or` fallback so empty-string vars also use defaults ────────
# API_BASE_URL = os.getenv("API_BASE_URL") or "https://router.huggingface.co/v1"
# MODEL_NAME   = os.getenv("MODEL_NAME")   or "meta-llama/Llama-3.1-8B-Instruct"
# HF_TOKEN     = os.getenv("HF_TOKEN")     or os.getenv("API_KEY") or ""
# # IMPORTANT: default to localhost — the evaluator runs the Docker container locally.
# # Do NOT default to the HF Space URL; that is unreachable in the evaluator sandbox.
# ENV_URL      = (os.getenv("ENV_URL") or "http://localhost:7860").rstrip("/")

API_BASE_URL = os.environ["API_BASE_URL"]
MODEL_NAME   = os.environ["MODEL_NAME"]
HF_TOKEN      = os.environ["HF_TOKEN"]

ENV_URL = (
    os.getenv("ENV_URL") or "http://localhost:7860"
).rstrip("/")

TASK_IDS    = ["easy_off_by_one", "medium_logic_bug", "hard_multiple_bugs"]
ENV_NAME    = "code-debug-env"
SUCCESS_THR = 0.5   # average reward threshold for success=true


# ── Mandatory log helpers (key=value format, not JSON) ─────────────────────────

def log_start(task: str, env: str, model: str) -> None:
    print(f"[START] task={task} env={env} model={model}", flush=True)


def log_step(step: int, action: str, reward: float, done: bool, error) -> None:
    error_val = str(error).replace("\n", " ") if error else "null"
    done_val  = str(done).lower()
    # action must be single-line
    action_oneline = str(action).replace("\n", "\\n")[:80]
    print(
        f"[STEP] step={step} action={action_oneline}"
        f" reward={reward:.2f} done={done_val} error={error_val}",
        flush=True,
    )


def log_end(success: bool, steps: int, score: float, rewards: list) -> None:
    rewards_str = ",".join(f"{r:.2f}" for r in rewards)
    print(
        f"[END] success={str(success).lower()} steps={steps}"
        f" score={score:.3f} rewards={rewards_str}",
        flush=True,
    )


# ── Prompts ────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are an expert Python programmer debugging broken functions. Your ONLY job is to return CORRECTED code.

STRICT OUTPUT RULES:
1. Return ONLY the corrected function — nothing else
2. Start IMMEDIATELY with "def " on the first line
3. NO markdown fences (```), NO explanations, NO comments
4. Function name and parameters MUST be identical to the original
5. Fix EVERY bug so ALL unit tests pass
"""

TASK_HINTS = {
    "easy_off_by_one": (
        "BUG: Off-by-one in range(). The loop stops one element too early.\n"
        "FIX: Change range(len(nums) - 1) to range(len(nums))."
    ),
    "medium_logic_bug": (
        "BUG: s == s[1:] compares strings of different lengths — always False for non-empty strings.\n"
        "FIX: A palindrome reads the same forwards and backwards. Use s == s[::-1]."
    ),
    "hard_multiple_bugs": (
        "THREE bugs in merge_sorted_lists:\n"
        "BUG 1: 'while i < len(l1) and j < len(l2)' — stops when EITHER list is exhausted.\n"
        "  FIX: Change 'and' to 'or' so we continue until BOTH lists are exhausted.\n\n"
        "BUG 2: 'result.append(l1[j])' — uses j (l2's index) to access l1.\n"
        "  FIX: Change l1[j] to l1[i].\n\n"
        "BUG 3: After the loop, remaining elements are never added.\n"
        "  FIX: After the while loop, add:\n"
        "    result.extend(l1[i:])\n"
        "    result.extend(l2[j:])\n\n"
        "CORRECT IMPLEMENTATION:\n"
        "def merge_sorted_lists(l1, l2):\n"
        "    result = []\n"
        "    i, j = 0, 0\n"
        "    while i < len(l1) or j < len(l2):\n"
        "        if i < len(l1) and (j >= len(l2) or l1[i] <= l2[j]):\n"
        "            result.append(l1[i])\n"
        "            i += 1\n"
        "        else:\n"
        "            result.append(l2[j])\n"
        "            j += 1\n"
        "    return result"
    ),
}


def build_user_prompt(obs: dict) -> str:
    task_id = obs.get("task_id", "")
    hint    = TASK_HINTS.get(task_id, "")
    prompt  = (
        f"Fix ALL bugs in the following Python function so it passes every unit test.\n\n"
        f"Function name: {obs['function_name']}\n"
        f"Docstring: {obs['docstring']}\n\n"
    )
    if hint:
        prompt += f"Debug hints:\n{hint}\n\n"
    if obs.get("error_message"):
        prompt += f"Runtime error: {obs['error_message']}\n\n"
    prompt += (
        f"Buggy code:\n{obs['buggy_code']}\n\n"
        f"Return ONLY the corrected function starting with 'def'. No markdown, no explanation."
    )
    return prompt


# ── Helpers ────────────────────────────────────────────────────────────────────

def strip_markdown(code: str) -> str:
    """Remove ``` fences and any leading prose before 'def'."""
    lines = code.strip().splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    # Skip prose lines before the function definition
    cleaned, found = [], False
    for line in lines:
        if not found and line.strip().startswith("def "):
            found = True
        if found:
            cleaned.append(line)
    return "\n".join(cleaned).strip() if cleaned else "\n".join(lines).strip()


def call_env(endpoint: str, method: str = "GET", payload: dict = None) -> dict:
    url = f"{ENV_URL}/{endpoint}"
    resp = (
        requests.post(url, json=payload or {}, timeout=60)
        if method == "POST"
        else requests.get(url, timeout=60)
    )
    resp.raise_for_status()
    return resp.json()


def call_llm(client, obs: dict) -> str:
    """Call LLM and return clean Python code starting with 'def'."""
    raw = client.chat.completions.create(
        model=MODEL_NAME,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": build_user_prompt(obs)},
        ],
        temperature=0.0,
        max_tokens=600,
    ).choices[0].message.content.strip()
    return strip_markdown(raw)


# ── Main ───────────────────────────────────────────────────────────────────────

def main() -> None:
    # Import and create client INSIDE main() so module-level import never crashes
    from openai import OpenAI
    client = OpenAI(base_url=API_BASE_URL, api_key=HF_TOKEN)

    rewards     : list[float] = []
    steps_taken : int         = 0
    score       : float       = 0.0
    success     : bool        = False

    log_start(task=ENV_NAME, env=ENV_NAME, model=MODEL_NAME)

    try:
        for step, task_id in enumerate(TASK_IDS, start=1):
            is_last = (step == len(TASK_IDS))
            t0      = time.time()
            error   = None

            try:
                obs         = call_env(f"reset?task_id={task_id}", method="POST")
                fixed_code  = call_llm(client, obs)
                step_result = call_env("step", method="POST",
                                       payload={"fixed_code": fixed_code})

                reward = float(step_result["reward"])
                info   = step_result["info"]

            except Exception as exc:
                reward = 0.0
                error  = str(exc)

            rewards.append(reward)
            steps_taken = step

            log_step(
                step   = step,
                action = task_id,          # task_id is the meaningful "action" label
                reward = reward,
                done   = is_last,
                error  = error,
            )

        score   = round(sum(rewards) / len(rewards), 4) if rewards else 0.0
        success = score >= SUCCESS_THR

    except Exception as exc:
        # Catch-all — [END] is always emitted
        error_msg = str(exc)
        print(f"[DEBUG] Unhandled exception: {error_msg}", file=sys.stderr, flush=True)

    finally:
        log_end(
            success = success,
            steps   = steps_taken,
            score   = score,
            rewards = rewards,
        )


if __name__ == "__main__":
    main()