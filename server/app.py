"""
FastAPI application for CodeDebugEnv.

Exposes the OpenEnv-compatible HTTP API:
  POST /reset          → initial observation
  POST /step           → step result
  GET  /state          → current state
  GET  /tasks          → task catalogue
  GET  /health         → liveness probe
  GET  /               → HTML landing page (required for HF Spaces iframe)
"""

from __future__ import annotations

from typing import Any

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pydantic import BaseModel
from models import Action, Observation, StepResult
from server.environment import TASKS, CodeDebugEnv

# ─────────────────────────────────────────────
# App & singleton env instance
# ─────────────────────────────────────────────

app = FastAPI(
    title="CodeDebugEnv",
    description=(
        "Real-world OpenEnv environment: an AI agent debugs broken Python "
        "functions and is evaluated by unit tests."
    ),
    version="1.0.0",
)

env = CodeDebugEnv()


# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    """HTML landing page — required so HF Spaces iframe renders correctly."""
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>CodeDebugEnv</title>
  <style>
    body  { font-family: monospace; background:#0d1117; color:#c9d1d9; margin:0; padding:40px; }
    h1    { color:#58a6ff; }
    h2    { color:#8b949e; border-bottom:1px solid #21262d; padding-bottom:6px; }
    a     { color:#58a6ff; }
    .tag  { background:#21262d; border:1px solid #30363d; border-radius:4px;
            padding:2px 8px; margin:2px; display:inline-block; font-size:13px; }
    table { border-collapse:collapse; margin-top:12px; width:100%; }
    th,td { border:1px solid #30363d; padding:8px 14px; text-align:left; }
    th    { background:#161b22; color:#58a6ff; }
    tr:hover { background:#161b22; }
    code  { background:#161b22; padding:2px 6px; border-radius:4px; color:#79c0ff; }
    pre   { background:#161b22; padding:16px; border-radius:8px; overflow:auto;
            border:1px solid #30363d; line-height:1.6; }
    .ok   { color:#3fb950; font-weight:bold; }
  </style>
</head>
<body>
  <h1>&#x1F41B; CodeDebugEnv</h1>
  <p>Real-world <strong>OpenEnv</strong> RL environment &mdash; an AI agent debugs broken Python functions, evaluated by hidden unit tests.</p>
  <p>Status: <span class="ok">&#x2713; Running</span> &nbsp;|&nbsp; Version: <code>1.0.0</code> &nbsp;|&nbsp; <a href="/docs">Swagger UI &#x2197;</a></p>

  <h2>API Endpoints</h2>
  <table>
    <tr><th>Method</th><th>Path</th><th>Description</th></tr>
    <tr><td>POST</td><td><a href="/docs#/default/reset_reset_post">/reset</a></td><td>Start a task, returns initial observation</td></tr>
    <tr><td>POST</td><td><a href="/docs#/default/step_step_post">/step</a></td> <td>Submit fixed code, returns reward + test results</td></tr>
    <tr><td>GET</td> <td><a href="/state">/state</a></td>  <td>Current environment state</td></tr>
    <tr><td>GET</td> <td><a href="/tasks">/tasks</a></td>  <td>List all available tasks</td></tr>
    <tr><td>GET</td> <td><a href="/health">/health</a></td><td>Liveness probe</td></tr>
  </table>

  <h2>Tasks</h2>
  <table>
    <tr><th>Task ID</th><th>Difficulty</th><th>Function</th><th>Bugs</th><th>Tests</th></tr>
    <tr><td><code>easy_off_by_one</code></td>   <td>&#x1F7E2; Easy</td>  <td>sum_list()</td>           <td>1</td><td>5</td></tr>
    <tr><td><code>medium_logic_bug</code></td>  <td>&#x1F7E1; Medium</td><td>is_palindrome()</td>       <td>1</td><td>8</td></tr>
    <tr><td><code>hard_multiple_bugs</code></td><td>&#x1F534; Hard</td>  <td>merge_sorted_lists()</td> <td>3</td><td>10</td></tr>
  </table>

  <h2>Quick Start</h2>
  <pre>
# 1. Reset to a task
curl -X POST "https://xelortop-meta-hf-codedebugenv.hf.space/reset?task_id=easy_off_by_one"

# 2. Submit your fix
curl -X POST "https://xelortop-meta-hf-codedebugenv.hf.space/step" \
     -H "Content-Type: application/json" \
     -d '{"fixed_code": "def sum_list(nums):\n    return sum(nums)"}'

# 3. Check state
curl https://xelortop-meta-hf-codedebugenv.hf.space/state</pre>

  <h2>Reward Function</h2>
  <table>
    <tr><th>Event</th><th>Reward</th></tr>
    <tr><td>Syntax valid</td>           <td>+0.10</td></tr>
    <tr><td>Runs without exception</td> <td>+0.10</td></tr>
    <tr><td>Each unit test passed</td>  <td>+0.80 / N</td></tr>
    <tr><td>All tests pass (hard)</td>  <td>+0.10 bonus</td></tr>
    <tr><td>Code unchanged</td>         <td>&minus;0.10</td></tr>
    <tr><td>Timeout / infinite loop</td><td>&minus;0.20</td></tr>
  </table>

  <br/>
  <span class="tag">openenv</span>
  <span class="tag">code-debugging</span>
  <span class="tag">reinforcement-learning</span>
  <span class="tag">software-engineering</span>
</body>
</html>"""
    return HTMLResponse(content=html, status_code=200)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "healthy"}


class ResetRequest(BaseModel):
    task_id: str = "easy_off_by_one"

@app.post("/reset", response_model=Observation)
def reset(
    task_id: str = "easy_off_by_one",
    body: ResetRequest = None,
) -> Observation:
    """Reset environment. Accepts task_id as query param OR JSON body field."""
    # Body takes priority over query param (graders may use either)
    if body is not None and body.task_id != "easy_off_by_one":
        task_id = body.task_id
    if task_id not in TASKS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown task_id. Choose from: {list(TASKS)}",
        )
    obs_dict = env.reset(task_id)
    return Observation(**obs_dict)


@app.post("/step", response_model=StepResult)
def step(action: Action) -> StepResult:
    """Submit a fixed-code action and receive a reward + observation."""
    try:
        obs_dict, reward, done, info = env.step(action.fixed_code)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return StepResult(
        observation=Observation(**obs_dict),
        reward=reward,
        done=done,
        info=info,
    )


@app.get("/state")
def state() -> dict[str, Any]:
    """Return current environment state."""
    return env.state()


@app.get("/tasks")
def list_tasks() -> list:
    """List all available tasks with metadata. Returns a list for spec compliance."""
    return [
        {
            "id": tid,
            "function_name": t["function_name"],
            "difficulty": t["difficulty"],
            "description": t["docstring"],
            "num_tests": len(t["tests"]),
            "has_grader": True,
            "score_range": {"min": 0.001, "max": 0.999},
        }
        for tid, t in TASKS.items()
    ]

@app.get("/tasks/{task_id}")
def get_task(task_id: str) -> dict[str, Any]:
    """Get a single task by ID."""
    if task_id not in TASKS:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
    t = TASKS[task_id]
    return {
        "id": task_id,
        "function_name": t["function_name"],
        "difficulty": t["difficulty"],
        "description": t["docstring"],
        "num_tests": len(t["tests"]),
        "has_grader": True,
        "score_range": {"min": 0.001, "max": 0.999},
    }


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────

def main(host: str = "0.0.0.0", port: int = 7860) -> None:
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CodeDebugEnv server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    main(host=args.host, port=args.port)  # fixed: was main() ignoring args