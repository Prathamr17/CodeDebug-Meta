---
title: Meta HF CodeDebug
emoji: 🐛
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
license: mit
tags:
    - openenv
    - code-debugging
    - reinforcement-learning
    - software-engineering
---

# 🐛 CodeDebug-Meta — OpenEnv Hackathon Round 1

A **real-world OpenEnv reinforcement-learning environment** where an AI agent debugs broken Python functions and is evaluated against hidden unit tests.

---

## Environment Overview

**Domain:** Automated Code Debugging

Software engineers spend a significant portion of their day debugging code. This environment simulates that workflow: the agent receives a buggy Python function and must return a corrected version. The environment executes the fix against a hidden test suite and returns a reward proportional to how many tests pass, with partial credit throughout the episode.

**Why this domain:**
- Entirely deterministic and reproducible grading (tests pass or fail — no ambiguity)
- Natural difficulty progression (1 bug → silent logic bug → 3 bugs)
- Directly relevant to how companies like Meta, GitHub, and Google evaluate code agents
- Clean action/observation spaces with no external dependencies

---

## Observation Space

| Field | Type | Description |
|---|---|---|
| `task_id` | string | Active task identifier |
| `function_name` | string | Name of the function to fix |
| `buggy_code` | string | The broken Python function |
| `docstring` | string | Description of intended behavior |
| `error_message` | string? | Runtime error if the code crashes |
| `test_results` | list[bool]? | Per-test pass/fail after a step |
| `attempt` | int | Number of steps taken |

## Action Space

| Field | Type | Description |
|---|---|---|
| `fixed_code` | string | Corrected Python function (raw code, no markdown) |

---

## Tasks

| Task ID | Difficulty | Function | Bugs | Tests |
|---|---|---|---|---|
| `easy_off_by_one` | 🟢 Easy | `sum_list()` | 1 — off-by-one in loop | 5 |
| `medium_logic_bug` | 🟡 Medium | `is_palindrome()` | 1 — silent logic error, no crash | 8 |
| `hard_multiple_bugs` | 🔴 Hard | `merge_sorted_lists()` | 3 — logic + index + missing tail | 10 |

---

## Reward Function

| Event | Reward |
|---|---|
| Syntax valid | +0.10 |
| Runs without exception | +0.10 |
| Each unit test passed | +0.80 / N |
| All tests pass on hard task | +0.10 bonus |
| Code unchanged from buggy input | −0.10 |
| Timeout / infinite loop detected | −0.20 |

Reward is clipped to **[0.0, 1.0]**.

---

## Setup & Usage

### Run locally

```bash
pip install -r requirements.txt
python server/app.py
```

Server starts at `http://localhost:7860`.

### API

```bash
# Reset to a task
curl -X POST "http://localhost:7860/reset?task_id=easy_off_by_one"

# Submit a fix
curl -X POST http://localhost:7860/step \
  -H "Content-Type: application/json" \
  -d '{"fixed_code": "def sum_list(nums):\n    return sum(nums)"}'

# Current state
curl http://localhost:7860/state

# List all tasks
curl http://localhost:7860/tasks
```

### Run with Docker

```bash
docker build -t code-debug-env .
docker run -p 7860:7860 \
  -e API_BASE_URL=https://router.huggingface.co/v1 \
  -e MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct \
  -e HF_TOKEN=hf_your_token \
  code-debug-env
```

### Run baseline inference

```bash
export API_BASE_URL=https://router.huggingface.co/v1
export MODEL_NAME=meta-llama/Llama-3.1-8B-Instruct
export HF_TOKEN=hf_your_token
export ENV_URL=https://xelortop-meta-hf-codedebug.hf.space
python inference.py
```

---

## Baseline Performance

Evaluated using `meta-llama/Llama-3.1-8B-Instruct`:

| Task | Difficulty | Reward | Tests Passed |
|---|---|---|---|
| `easy_off_by_one` | 🟢 Easy | 1.00 | 5/5 |
| `medium_logic_bug` | 🟡 Medium | 0.90 | 7/8 |
| `hard_multiple_bugs` | 🔴 Hard | 0.50 | 5/10 |
| **Average** | — | **0.80** | **17/23** |

---

## Tags

`openenv` · `code-debugging` · `reinforcement-learning` · `software-engineering`
