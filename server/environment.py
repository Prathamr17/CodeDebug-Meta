"""
CodeDebugEnv — core environment logic.

Three tasks (easy → medium → hard) where an agent receives a buggy Python
function and must return the corrected version.  Rewards are partial and
deterministic, suitable for RL training.
"""
import ast
import sys
from typing import Any

# ─────────────────────────────────────────────
# Task Definitions
# ─────────────────────────────────────────────

TASKS: dict[str, dict[str, Any]] = {
    "easy_off_by_one": {
        "function_name": "sum_list",
        "docstring": (
            "Returns the sum of all elements in a list of numbers. "
            "Example: sum_list([1, 2, 3]) == 6"
        ),
        "buggy_code": (
            "def sum_list(nums):\n"
            "    total = 0\n"
            "    for i in range(len(nums) - 1):  # bug here\n"
            "        total += nums[i]\n"
            "    return total"
        ),
        "correct_code": (
            "def sum_list(nums):\n"
            "    total = 0\n"
            "    for i in range(len(nums)):\n"
            "        total += nums[i]\n"
            "    return total"
        ),
        "tests": [
            ("sum_list([1, 2, 3])", 6),
            ("sum_list([0, 0, 0])", 0),
            ("sum_list([10])", 10),
            ("sum_list([])", 0),
            ("sum_list([-1, -2, -3])", -6),
        ],
        "difficulty": "easy",
    },
    "medium_logic_bug": {
        "function_name": "is_palindrome",
        "docstring": (
            "Returns True if the string s is a palindrome (reads the same forwards "
            "and backwards), ignoring case. "
            "Example: is_palindrome('Racecar') == True, is_palindrome('hello') == False"
        ),
        "buggy_code": (
            "def is_palindrome(s):\n"
            "    s = s.lower()\n"
            "    return s == s[1:]  # bug here"
        ),
        "correct_code": (
            "def is_palindrome(s):\n"
            "    s = s.lower()\n"
            "    return s == s[::-1]"
        ),
        "tests": [
            ("is_palindrome('racecar')", True),
            ("is_palindrome('Racecar')", True),
            ("is_palindrome('hello')", False),
            ("is_palindrome('')", True),
            ("is_palindrome('a')", True),
            ("is_palindrome('ab')", False),
            ("is_palindrome('aba')", True),
            ("is_palindrome('abba')", True),
        ],
        "difficulty": "medium",
    },
    "hard_multiple_bugs": {
        "function_name": "merge_sorted_lists",
        "docstring": (
            "Merges two sorted lists into one sorted list. "
            "Example: merge_sorted_lists([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]"
        ),
        "buggy_code": (
            "def merge_sorted_lists(l1, l2):\n"
            "    result = []\n"
            "    i, j = 0, 0\n"
            "    while i < len(l1) and j < len(l2):  # bug 1: 'and' should be 'or'\n"
            "        if l1[i] < l2[j]:\n"
            "            result.append(l1[j])  # bug 2: l1[j] should be l1[i]\n"
            "            i += 1\n"
            "        else:\n"
            "            result.append(l2[j])\n"
            "            j += 1\n"
            "    return result  # bug 3: missing leftover elements"
        ),
        "correct_code": (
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
        "tests": [
            ("merge_sorted_lists([1, 3, 5], [2, 4, 6])", [1, 2, 3, 4, 5, 6]),
            ("merge_sorted_lists([], [1, 2, 3])", [1, 2, 3]),
            ("merge_sorted_lists([1, 2, 3], [])", [1, 2, 3]),
            ("merge_sorted_lists([], [])", []),
            ("merge_sorted_lists([1], [1])", [1, 1]),
            ("merge_sorted_lists([1, 2], [3, 4])", [1, 2, 3, 4]),
            ("merge_sorted_lists([3, 4], [1, 2])", [1, 2, 3, 4]),
            ("merge_sorted_lists([1, 1, 2], [1, 3])", [1, 1, 1, 2, 3]),
            ("merge_sorted_lists([-3, -1], [-2, 0])", [-3, -2, -1, 0]),
            ("merge_sorted_lists([5], [1, 2, 3, 4, 6])", [1, 2, 3, 4, 5, 6]),
        ],
        "difficulty": "hard",
    },
}

TASK_ORDER = ["easy_off_by_one", "medium_logic_bug", "hard_multiple_bugs"]


# ─────────────────────────────────────────────
# Timeout helper — thread-based, safe in any thread (FastAPI async workers)
# ─────────────────────────────────────────────

import concurrent.futures as _cf

def _run_with_timeout(expr: str, namespace: dict, timeout: int = 3):
    """Evaluate *expr* in *namespace* with a thread-based timeout.
    Uses threads instead of SIGALRM so it works inside FastAPI async workers.
    """
    with _cf.ThreadPoolExecutor(max_workers=1) as ex:
        future = ex.submit(eval, expr, dict(namespace))
        try:
            return future.result(timeout=timeout)
        except _cf.TimeoutError:
            raise TimeoutError("Execution timed out")


# ─────────────────────────────────────────────
# Environment class
# ─────────────────────────────────────────────

class CodeDebugEnv:
    """
    Stateful environment: one task per episode.
    reset(task_id) → initial Observation dict
    step(fixed_code) → (obs, reward, done, info)
    state() → current state dict
    """

    def __init__(self) -> None:
        self.current_task_id: str | None = None
        self.current_task: dict | None = None
        self.attempt: int = 0
        self.done: bool = False
        self._task_cycle_index: int = 0  # cycles tasks on bare reset()

    # ── OpenEnv API ──────────────────────────

    def reset(self, task_id: str | None = None) -> dict:
        if task_id is None:
            # Cycle easy → medium → hard → easy … so the evaluator's
            # HTTPEnvClient (which always sends POST /reset with body {})
            # sees all three graders across successive calls.
            task_id = TASK_ORDER[self._task_cycle_index % len(TASK_ORDER)]
            self._task_cycle_index += 1
        if task_id not in TASKS:
            raise ValueError(f"Unknown task_id '{task_id}'. Valid: {list(TASKS)}")
        self.current_task_id = task_id
        self.current_task = TASKS[task_id]
        self.attempt = 0
        self.done = False
        return self._obs(error_message=None, test_results=None)

    def step(self, fixed_code: str) -> tuple[dict, float, bool, dict]:
        if self.current_task is None:
            self.reset()  # first call ever
        if self.done:
            self.reset(task_id=self.current_task_id)  # auto-reset after done

        self.attempt += 1
        task = self.current_task
        code = fixed_code

        reward = 0.0
        syntax_valid = False
        runs_without_error = False
        test_results: list[bool] = []
        error_message: str | None = None
        feedback_parts: list[str] = []

        # 1. Syntax check (+0.1)
        try:
            ast.parse(code)
            syntax_valid = True
            reward += 0.1
            feedback_parts.append("✓ Syntax valid")
        except SyntaxError as e:
            error_message = f"SyntaxError: {e}"
            feedback_parts.append(f"✗ Syntax error: {e}")

        # 2. No-change penalty (−0.1)
        if code.strip() == task["buggy_code"].strip():
            reward -= 0.1
            feedback_parts.append("✗ Code unchanged from buggy input")

        # 3. Execute + run tests (+0.1 no-crash, +0.8/N per test)
        if syntax_valid:
            ns: dict = {}
            try:
                exec(code, ns)
                runs_without_error = True
                reward += 0.1
                feedback_parts.append("✓ Runs without error")
            except Exception as e:
                error_message = f"RuntimeError: {e}"
                feedback_parts.append(f"✗ Runtime error: {e}")

            if runs_without_error:
                n = len(task["tests"])
                per_test = 0.8 / n
                timed_out = False
                for expr, expected in task["tests"]:
                    try:
                        result = _run_with_timeout(expr, ns, timeout=3)
                        passed = result == expected
                    except TimeoutError:
                        passed = False
                        timed_out = True
                    except Exception:
                        passed = False
                    test_results.append(passed)
                    if passed:
                        reward += per_test

                if timed_out:
                    reward -= 0.2
                    feedback_parts.append("✗ Timeout — infinite loop?")

                passed_count = sum(test_results)
                feedback_parts.append(f"Tests: {passed_count}/{n}")

                # Bonus for perfect hard score
                if task["difficulty"] == "hard" and passed_count == n:
                    reward += 0.1

        reward = round(min(max(reward, 0.0), 1.0), 4)
        self.done = True

        obs = self._obs(error_message=error_message, test_results=test_results)
        info = {
            "syntax_valid": syntax_valid,
            "runs_without_error": runs_without_error,
            "tests_passed": sum(test_results),
            "tests_total": len(task["tests"]),
            "difficulty": task["difficulty"],
            "feedback": " | ".join(feedback_parts),
        }
        return obs, reward, self.done, info

    def state(self) -> dict:
        return {
            "current_task_id": self.current_task_id,
            "attempt": self.attempt,
            "done": self.done,
        }

    # ── helpers ──────────────────────────────

    def _obs(self, error_message, test_results) -> dict:
        task = self.current_task
        return {
            "task_id": self.current_task_id,
            "function_name": task["function_name"] if task else "",
            "buggy_code": task["buggy_code"] if task else "",
            "docstring": task["docstring"] if task else "",
            "error_message": error_message,
            "test_results": test_results,
            "attempt": self.attempt,
        }