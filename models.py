"""
Pydantic models for CodeDebugEnv — shared between server and client.
"""
from typing import Any
from pydantic import BaseModel


class Observation(BaseModel):
    task_id: str
    function_name: str
    buggy_code: str
    docstring: str
    error_message: str | None = None
    test_results: list[bool] | None = None
    attempt: int = 0


class Action(BaseModel):
    fixed_code: str


class StepResult(BaseModel):
    observation: Observation
    reward: float
    done: bool
    info: dict[str, Any]
