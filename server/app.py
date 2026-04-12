"""
FastAPI application for CodeDebugEnv — fully OpenEnv-spec compliant.

Uses openenv_core.create_app() for the mandatory routes:
  POST /reset    body: {} or {"task_id": "..."}
  POST /step     body: {"action": {"fixed_code": "..."}}
  GET  /state    → current state dict
  GET  /health   → {"status": "healthy"}

Supplemental routes added on top:
  GET  /         → HTML landing page (required for HF Spaces iframe)
  GET  /tasks    → task catalogue with grader metadata
  GET  /tasks/{task_id}
"""

from __future__ import annotations

import sys
import os
from dataclasses import asdict
from typing import Any, Dict, List, Optional

import uvicorn
from fastapi import Body, FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse

# Allow imports from project root when run as `python server/app.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from server.environment import (
    TASK_ORDER,
    TASKS,
    CodeDebugAction,
    CodeDebugEnv,
    CodeDebugObservation,
)

try:
    from openenv_core.env_server.http_server import create_app
    _HAS_OPENENV = True
except Exception:
    _HAS_OPENENV = False

# ─────────────────────────────────────────────
# Singleton env
# ─────────────────────────────────────────────

env = CodeDebugEnv()

# ─────────────────────────────────────────────
# Build app via openenv_core.create_app (gives /reset /step /state /health)
# ─────────────────────────────────────────────

if _HAS_OPENENV:
    app = create_app(env, CodeDebugAction, CodeDebugObservation, env_name="code-debug-env")
else:
    # Fallback: manual FastAPI (should never be reached in production)
    app = FastAPI(title="CodeDebugEnv", version="1.0.0")

SPACE_URL = "https://xelortop-meta-hf-codedebug.hf.space"


# ─────────────────────────────────────────────
# PATCH /reset to accept task_id in body
# ─────────────────────────────────────────────
# create_app registers /reset calling env.reset() with no args (cycles tasks).
# We override /reset here so callers can also pin a specific task_id.
# FastAPI uses the LAST route registered for the same path+method, so this
# override replaces the create_app version.

@app.post("/reset")
async def reset_override(request: Request) -> Dict[str, Any]:
    """
    Reset environment.

    Accepts:
      {}                         → cycle to next task (easy → medium → hard → …)
      {"task_id": "medium_logic_bug"}  → pin to specific task
    """
    import asyncio

    body: Dict[str, Any] = {}
    try:
        body = await request.json()
    except Exception:
        pass

    task_id = body.get("task_id") or None

    loop = asyncio.get_event_loop()
    obs: CodeDebugObservation = await loop.run_in_executor(
        None, lambda: env.reset(task_id=task_id)
    )

    obs_dict = asdict(obs)
    reward = obs_dict.pop("reward", None)
    done = obs_dict.pop("done", False)
    obs_dict.pop("metadata", None)

    return {"observation": obs_dict, "reward": reward, "done": done}


# ─────────────────────────────────────────────
# Supplemental routes
# ─────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
def root() -> HTMLResponse:
    """HTML landing page — required so HF Spaces iframe renders correctly."""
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
    <tr><td><code>POST</code></td><td><code>/reset</code></td><td>Start a task &rarr; initial observation (cycles easy&rarr;medium&rarr;hard)</td></tr>
    <tr><td><code>POST</code></td><td><code>/step</code></td><td>Submit fixed code &rarr; reward + test results</td></tr>
    <tr><td><code>GET</code></td> <td><a href="/state"><code>/state</code></a></td><td>Current environment state</td></tr>
    <tr><td><code>GET</code></td> <td><a href="/tasks"><code>/tasks</code></a></td><td>Task catalogue with grader info</td></tr>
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
      <td><span class="ok">1.00</span></td>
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
# Reset (cycles through tasks automatically)
curl -X POST {SPACE_URL}/reset -H "Content-Type: application/json" -d '{{}}'

# Reset to a specific task
curl -X POST {SPACE_URL}/reset \\
     -H "Content-Type: application/json" \\
     -d '{{"task_id": "easy_off_by_one"}}'

# Submit your fix
curl -X POST {SPACE_URL}/step \\
     -H "Content-Type: application/json" \\
     -d '{{"action": {{"fixed_code": "def sum_list(nums):\\n    return sum(nums)"}}}}'</pre>

  <br/>
  <span class="tag">openenv</span>
  <span class="tag">code-debugging</span>
  <span class="tag">reinforcement-learning</span>
  <span class="tag">software-engineering</span>
</body>
</html>"""
    return HTMLResponse(content=html, status_code=200)


@app.get("/tasks")
def list_tasks() -> List[Dict[str, Any]]:
    """Task catalogue — returns list with has_grader=true for all tasks."""
    return [
        {
            "id": tid,
            "function_name": t["function_name"],
            "difficulty": t["difficulty"],
            "description": t["docstring"],
            "num_tests": len(t["tests"]),
            "has_grader": True,
            "score_range": {"min": 0.0, "max": 1.0},
        }
        for tid, t in TASKS.items()
    ]


@app.get("/tasks/{task_id}")
def get_task(task_id: str) -> Dict[str, Any]:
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
        "score_range": {"min": 0.0, "max": 1.0},
    }


# ─────────────────────────────────────────────
# Entry point (required by openenv validate)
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