"""Read and write rollout result records."""

from __future__ import annotations

import io
import json
import os
import uuid
from pathlib import Path
from typing import Any

import zstandard

_ZSTD_SUFFIX = ".json.zst"
_ZSTD_LEVEL = 3


def compressed_result_path(task_dir: Path, session_id: str) -> Path:
    """Return the path for one compressed session result."""
    return task_dir / f"ses_{session_id}{_ZSTD_SUFFIX}"


def list_result_paths(task_dir: Path) -> list[Path]:
    """List session results and prefer compressed files for duplicate sessions."""
    paths_by_session: dict[str, Path] = {}
    for path in sorted(task_dir.glob("ses_*.json")):
        paths_by_session[_session_key(path)] = path
    for path in sorted(task_dir.glob(f"ses_*{_ZSTD_SUFFIX}")):
        paths_by_session[_session_key(path)] = path
    return [paths_by_session[key] for key in sorted(paths_by_session)]


def session_id_for_path(path: Path) -> str | None:
    """Return the session ID encoded in a result filename."""
    key = _session_key(path)
    if not key.startswith("ses_"):
        return None
    return key.removeprefix("ses_")


def read_result_json(path: Path) -> dict[str, Any]:
    """Read a compressed result or a legacy plain JSON result."""
    try:
        if path.name.endswith(_ZSTD_SUFFIX):
            with path.open("rb") as raw:
                with zstandard.ZstdDecompressor().stream_reader(raw) as compressed:
                    with io.TextIOWrapper(compressed, encoding="utf-8") as text:
                        value = json.load(text)
        else:
            with path.open("r", encoding="utf-8") as text:
                value = json.load(text)
    except FileNotFoundError:
        raise
    except (OSError, UnicodeError, ValueError, zstandard.ZstdError) as exc:
        raise ValueError(f"failed to read rollout result: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"rollout result is not a JSON object: {path}")
    return value


def write_result_json(path: Path, payload: dict[str, Any]) -> None:
    """Atomically write one zstd-compressed JSON result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{uuid.uuid4().hex}")
    try:
        with temporary.open("xb") as raw:
            with zstandard.ZstdCompressor(level=_ZSTD_LEVEL).stream_writer(
                raw,
                closefd=False,
            ) as compressed:
                text = io.TextIOWrapper(compressed, encoding="utf-8")
                try:
                    json.dump(payload, text, separators=(",", ":"), default=str)
                    text.flush()
                finally:
                    text.detach()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _session_key(path: Path) -> str:
    name = path.name
    if name.endswith(_ZSTD_SUFFIX):
        return name[: -len(_ZSTD_SUFFIX)]
    if name.endswith(".json"):
        return name[: -len(".json")]
    return path.stem
