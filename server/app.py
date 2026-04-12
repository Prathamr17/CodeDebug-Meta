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

SPACE_URL = "https://xelortop-meta-hf-codedebug.hf.space"

# ─────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>CodeDebugEnv</title>
  <style>
    *     {{ box-sizing:border-box; margin:0; padding:0; }}
    body  {{ font-family:'Segoe UI',system-ui,monospace; background:#0d1117;
             color:#c9d1d9; padding:32px 24px; max-width:860px; margin:auto; line-height:1.6; }}
    h1    {{ color:#58a6ff; font-size:1.6rem; margin-bottom:4px; }}
    h2    {{ color:#8b949e; font-size:0.95rem; text-transform:uppercase;
             letter-spacing:.08em; margin:28px 0 10px; border-bottom:1px solid #21262d;
             padding-bottom:6px; }}
    p     {{ color:#8b949e; font-size:0.9rem; margin-bottom:8px; }}
    a     {{ color:#58a6ff; text-decoration:none; }}
    a:hover{{ text-decoration:underline; }}
    .ok   {{ color:#3fb950; font-weight:600; }}
    .pill {{ display:inline-block; padding:2px 10px; border-radius:20px;
             font-size:0.78rem; font-weight:600; }}
    .easy   {{ background:#0d4429; color:#3fb950; }}
    .medium {{ background:#3d2a00; color:#e3b341; }}
    .hard   {{ background:#3d0f0f; color:#f85149; }}
    table {{ width:100%; border-collapse:collapse; margin-top:4px; font-size:0.88rem; }}
    th,td {{ border:1px solid #21262d; padding:8px 12px; text-align:left; }}
    th    {{ background:#161b22; color:#58a6ff; font-weight:600; }}
    tr:hover td {{ background:#161b22; }}
    code  {{ background:#161b22; color:#79c0ff; padding:1px 6px;
             border-radius:4px; font-size:0.85em; }}
    pre   {{ background:#161b22; border:1px solid #30363d; border-radius:6px;
             padding:14px 16px; overflow-x:auto; font-size:0.82rem; line-height:1.7; }}
    .tag  {{ background:#21262d; border:1px solid #30363d; border-radius:4px;
             padding:2px 8px; font-size:0.78rem; display:inline-block; margin:2px; }}
    .meta {{ display:flex; gap:16px; align-items:center; flex-wrap:wrap;
             font-size:0.85rem; color:#8b949e; margin-top:6px; }}
  </style>
</head>
<body>

  <h1>&#x1F41B; CodeDebugEnv</h1>
  <div class="meta">
    <span class="ok">&#x2713; Running</span>
    <span>v1.0.0</span>
    <a href="/docs">Swagger UI &#x2197;</a>
    <a href="/tasks">Tasks JSON &#x2197;</a>
  </div>
  <p style="margin-top:12px;">
    Real-world <strong style="color:#c9d1d9;">OpenEnv</strong> RL environment &mdash;
    an AI agent receives a buggy Python function and must return the corrected version,
    evaluated by hidden unit tests with partial-progress rewards.
  </p>

  <h2>API Endpoints</h2>
  <table>
    <tr><th>Method</th><th>Path</th><th>Description</th></tr>
    <tr><td><code>POST</code></td><td><a href="/docs#/default/reset_reset_post"><code>/reset</code></a></td><td>Start a task &rarr; initial observation</td></tr>
    <tr><td><code>POST</code></td><td><a href="/docs#/default/step_step_post"><code>/step</code></a></td><td>Submit fixed code &rarr; reward + test results</td></tr>
    <tr><td><code>GET</code></td> <td><a href="/state"><code>/state</code></a></td><td>Current environment state</td></tr>
    <tr><td><code>GET</code></td> <td><a href="/tasks"><code>/tasks</code></a></td><td>List all tasks with metadata</td></tr>
    <tr><td><code>GET</code></td> <td><a href="/health"><code>/health</code></a></td><td>Liveness probe</td></tr>
  </table>

  <h2>Tasks</h2>
  <table>
    <tr><th>Task ID</th><th>Difficulty</th><th>Function</th><th>Bugs</th><th>Tests</th><th>Baseline</th></tr>
    <tr>
      <td><code>easy_off_by_one</code></td>
      <td><span class="pill easy">Easy</span></td>
      <td><code>sum_list()</code></td><td>1</td><td>5</td>
      <td><span class="ok">1.00</span></td>
    </tr>
    <tr>
      <td><code>medium_logic_bug</code></td>
      <td><span class="pill medium">Medium</span></td>
      <td><code>is_palindrome()</code></td><td>1</td><td>8</td>
      <td><span class="ok">1.00</span></td>
    </tr>
    <tr>
      <td><code>hard_multiple_bugs</code></td>
      <td><span class="pill hard">Hard</span></td>
      <td><code>merge_sorted_lists()</code></td><td>3</td><td>10</td>
      <td style="color:#e3b341;">0.28</td>
    </tr>
  </table>

  <h2>Reward Function</h2>
  <table>
    <tr><th>Event</th><th>Reward</th></tr>
    <tr><td>Syntax valid</td>              <td><span class="ok">+0.10</span></td></tr>
    <tr><td>Runs without exception</td>    <td><span class="ok">+0.10</span></td></tr>
    <tr><td>Each unit test passed</td>     <td><span class="ok">+0.80 / N</span></td></tr>
    <tr><td>All tests pass (hard only)</td><td><span class="ok">+0.10 bonus</span></td></tr>
    <tr><td>Code unchanged from input</td> <td style="color:#f85149;">&#8722;0.10</td></tr>
    <tr><td>Timeout / infinite loop</td>   <td style="color:#f85149;">&#8722;0.20</td></tr>
  </table>

  <h2>Quick Start</h2>
  <pre>
# 1. Reset to a task
curl -X POST "{SPACE_URL}/reset?task_id=easy_off_by_one"

# 2. Submit your fix
curl -X POST "{SPACE_URL}/step" \\
     -H "Content-Type: application/json" \\
     -d '{{"fixed_code": "def sum_list(nums):\\n    return sum(nums)"}}'

# 3. Check state
curl {SPACE_URL}/state</pre>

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
    return {{"status": "healthy"}}


@app.post("/reset", response_model=Observation)
def reset(task_id: str = "easy_off_by_one") -> Observation:
    """Reset the environment for a given task and return the initial observation."""
    if task_id not in TASKS:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown task_id. Choose from: {{list(TASKS)}}",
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
def list_tasks() -> dict[str, Any]:
    """List all available tasks with metadata."""
    return {{
        tid: {{
            "function_name": t["function_name"],
            "difficulty":    t["difficulty"],
            "docstring":     t["docstring"],
            "num_tests":     len(t["tests"]),
        }}
        for tid, t in TASKS.items()
    }}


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
    main()  # uses default host/port for HF Spaces