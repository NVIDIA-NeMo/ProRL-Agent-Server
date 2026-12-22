"""Async rollout submission and validation of path-delivered results."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from polar.platform.result_store import read_result_json, session_id_for_path
from polar.rollout.models import SessionResult, TaskResult, TaskStatus


def load_task_result(
    task: TaskResult, *, allowed_root: Path | str | None, expected_sessions: int
) -> TaskResult:
    """Load a completed task from a trusted shared directory in submission order."""
    if task.status != "completed":
        return task
    if task.results:
        results = task.results
    else:
        if not task.result_paths or len(task.result_paths) != expected_sessions:
            raise ValueError("incomplete path-delivered task")
        if allowed_root is None or not Path(allowed_root).is_absolute():
            raise ValueError("path delivery requires an absolute allowed_root")
        root = Path(allowed_root).resolve(strict=True)
        results = []
        for filename in task.result_paths:
            path = Path(filename)
            if not path.is_absolute():
                raise ValueError("relative result path")
            resolved = path.resolve(strict=True)
            if not resolved.is_relative_to(root) or not resolved.is_file():
                raise ValueError("result path outside allowed_root")
            payload = read_result_json(resolved)
            trajectory = payload.get("trajectory")
            if not isinstance(trajectory, dict):
                raise ValueError("expected a trajectory object")
            trajectory.setdefault("status", payload.get("status"))
            trajectory.setdefault("error", payload.get("error"))
            result = SessionResult.model_validate(payload)
            if result.session_id != session_id_for_path(resolved):
                raise ValueError("result session_id does not match filename")
            results.append(result)
    if len(results) != expected_sessions:
        raise ValueError("incomplete task results")
    if any(result.task_id != task.task_id for result in results):
        raise ValueError("result task_id mismatch")
    if len({result.session_id for result in results}) != len(results):
        raise ValueError("duplicate session_id")
    return task.model_copy(update={"results": results})


async def submit_and_wait(
    client: httpx.AsyncClient,
    base_url: str,
    payload: dict[str, Any],
    *,
    allowed_root: Path | str | None = None,
    poll_interval: float = 2.0,
) -> TaskResult:
    """Submit one task, then poll and load its terminal result.

    A caller can bound the total wait with asyncio.timeout. HTTP client
    deadlines apply to individual calls. Never retry a submission here.
    """
    url = base_url.rstrip("/") + "/rollout/task"
    response = await client.post(f"{url}/submit", json=payload)
    response.raise_for_status()
    task_id = response.json()["task_id"]
    if task_id != payload["task_id"]:
        raise ValueError("submitted task_id mismatch")
    while True:
        await asyncio.sleep(poll_interval)
        try:
            response = await client.get(f"{url}/{quote(task_id, safe='')}")
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code in {429, 502, 503, 504}:
                continue
            raise
        except httpx.TransportError:
            continue
        status = TaskStatus.model_validate(response.json())
        if status.task_id != task_id:
            raise ValueError("polled task_id mismatch")
        if status.status in ("completed", "failed"):
            task = TaskResult(task_id=task_id, status=status.status, results=status.results,
                              result_paths=status.result_paths)
            return await asyncio.to_thread(
                load_task_result, task, allowed_root=allowed_root,
                expected_sessions=int(payload.get("num_samples", 1)),
            )
