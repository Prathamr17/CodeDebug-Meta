"""
CodeDebugEnv — core environment logic.

Three tasks (easy → medium → hard) where an agent receives a buggy Python
function and must return the corrected version.  Rewards are partial and
deterministic, suitable for RL training.

KEY FIX: Replaced SIGALRM with concurrent.futures timeout.
SIGALRM only works from the main thread. FastAPI runs sync route handlers
in a threadpool, so signal.signal() raised ValueError and every test
silently failed → 0 tests passed → reward always 0.2.
"""
import ast
import concurrent.futures
from typing import Any


# ─────────────────────────────────────────────
# Task Definitions
# ─────────────────────────────────────────────

TASKS: dict[str, dict[str, Any]] = {
    "easy_off_by_one": {
        "function_name": "sum_list",
        "difficulty": "easy",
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
        "tests": [
            ("sum_list([1, 2, 3])", 6),
            ("sum_list([0, 0, 0])", 0),
            ("sum_list([10])", 10),
            ("sum_list([])", 0),
            ("sum_list([-1, -2, -3])", -6),
        ],
    },
    "medium_logic_bug": {
        "function_name": "is_palindrome",
        "difficulty": "medium",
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
    },
    "hard_multiple_bugs": {
        "function_name": "merge_sorted_lists",
        "difficulty": "hard",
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
    },
}


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def _strip_markdown(code: str) -> str:
    """Remove ```python / ``` fences and leading prose before 'def'."""
    lines = code.strip().splitlines()
    if lines and lines[0].strip().startswith("```"):
        lines = lines[1:]
    if lines and lines[-1].strip().startswith("```"):
        lines = lines[:-1]
    # Skip leading prose before the function definition
    cleaned = []
    found_def = False
    for line in lines:
        if not found_def and line.strip().startswith("def "):
            found_def = True
        if found_def:
            cleaned.append(line)
    if cleaned:
        return "\n".join(cleaned).strip()
    return "\n".join(lines).strip()


def _safe_eval(expr: str, namespace: dict, timeout: int = 5) -> Any:
    """
    Evaluate expr in namespace with a timeout.

    Uses concurrent.futures so it is safe from ANY thread, including
    FastAPI's worker threadpool. SIGALRM-based timeout is NOT used because
    signal.signal() raises ValueError when called from a non-main thread.
    """
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(eval, expr, namespace)
        try:
            return future.result(timeout=timeout)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(f"Eval timed out after {timeout}s")


# ─────────────────────────────────────────────
# Environment
# ─────────────────────────────────────────────

class CodeDebugEnv:
    """
    Stateful single-turn code-debugging RL environment.

    reset(task_id) -> initial observation dict
    step(fixed_code) -> (obs_dict, reward, done, info)
    state() -> current state dict
    """

    def __init__(self) -> None:
        self.current_task_id: str | None = None
        self.current_task: dict | None = None
        self.attempt: int = 0
        self.done: bool = False

    def reset(self, task_id: str = "easy_off_by_one") -> dict:
        if task_id not in TASKS:
            raise ValueError(
                f"Unknown task_id '{task_id}'. Valid: {list(TASKS)}"
            )
        self.current_task_id = task_id
        self.current_task    = TASKS[task_id]
        self.attempt         = 0
        self.done            = False
        return self._make_obs(None, None)

    def step(self, fixed_code: str) -> tuple[dict, float, bool, dict]:
        if self.done or self.current_task is None:
            raise ValueError("Call reset() before step().")

        self.attempt += 1
        task = self.current_task
        code = _strip_markdown(fixed_code)

        reward             = 0.0
        syntax_valid       = False
        runs_without_error = False
        test_results: list[bool] = []
        error_message: str | None = None
        feedback: list[str] = []

        # 1. Syntax check (+0.1)
        try:
            ast.parse(code)
            syntax_valid = True
            reward += 0.1
            feedback.append("\u2713 Syntax valid")
        except SyntaxError as e:
            error_message = f"SyntaxError: {e}"
            feedback.append(f"Syntax error: {e}")

        # 2. No-change penalty (-0.1)
        if code.strip() == task["buggy_code"].strip():
            reward -= 0.1
            feedback.append("Code unchanged from buggy input")

        # 3. Execute + run unit tests
        if syntax_valid:
            ns: dict = {"__builtins__": __builtins__}
            try:
                exec(code, ns)
                runs_without_error = True
                reward += 0.1
                feedback.append("\u2713 Runs without error")
            except Exception as e:
                error_message = f"RuntimeError: {e}"
                feedback.append(f"Runtime error: {e}")

            if runs_without_error:
                n         = len(task["tests"])
                per_test  = 0.8 / n
                timed_out = False

                for expr, expected in task["tests"]:
                    try:
                        result = _safe_eval(expr, ns, timeout=5)
                        passed = (result == expected)
                    except TimeoutError:
                        passed    = False
                        timed_out = True
                    except Exception:
                        passed = False
                    test_results.append(passed)
                    if passed:
                        reward += per_test

                if timed_out:
                    reward -= 0.2
                    feedback.append("Timeout — infinite loop?")

                passed_count = sum(test_results)
                feedback.append(f"Tests: {passed_count}/{n}")

                if task["difficulty"] == "hard" and passed_count == n:
                    reward += 0.1   # bonus for perfect hard score

        reward    = round(min(max(reward, 0.0), 1.0), 4)
        self.done = True

        return (
            self._make_obs(error_message, test_results),
            reward,
            self.done,
            {
                "syntax_valid":       syntax_valid,
                "runs_without_error": runs_without_error,
                "tests_passed":       sum(test_results),
                "tests_total":        len(task["tests"]),
                "difficulty":         task["difficulty"],
                "feedback":           " | ".join(feedback),
            },
        )

    def state(self) -> dict:
        return {
            "current_task_id": self.current_task_id,
            "attempt":         self.attempt,
            "done":            self.done,
        }

    def _make_obs(self, error_message, test_results) -> dict:
        t = self.current_task
        return {
            "task_id":       self.current_task_id,
            "function_name": t["function_name"] if t else "",
            "buggy_code":    t["buggy_code"]    if t else "",
            "docstring":     t["docstring"]     if t else "",
            "error_message": error_message,
            "test_results":  test_results,
            "attempt":       self.attempt,
        }
