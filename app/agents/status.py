"""Pipeline step status helpers for console + agent-trace tracking."""

from __future__ import annotations

from typing import Any

from app.core.logging import get_logger

logger = get_logger(__name__)

STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_ERROR = "error"
STATUS_START = "start"


def format_step_line(step: str, status: str, detail: str) -> str:
    tag = status.upper()
    return f"[PIPELINE] {tag:<5} | {step} | {detail}"


def emit_step(
    step: str,
    status: str,
    detail: str,
    **extra: Any,
) -> str:
    """Print + log one pipeline status line; return the human message."""
    line = format_step_line(step, status, detail)
    print(line, flush=True)
    log_fn = (
        logger.error
        if status == STATUS_ERROR
        else (logger.warning if status == STATUS_WARN else logger.info)
    )
    log_fn("pipeline_step", step=step, status=status, detail=detail, **extra)
    return line


def append_trace(
    state: dict[str, Any],
    agent: str,
    detail: str,
    status: str = STATUS_OK,
) -> list[dict[str, Any]]:
    trace = list(state.get("trace") or [])
    trace.append(
        {
            "agent": agent,
            "detail": detail,
            "status": status,
        }
    )
    return trace


def append_message(state: dict[str, Any], message: str) -> list[str]:
    messages = list(state.get("messages") or [])
    messages.append(message)
    return messages


def count_summary(**counts: Any) -> str:
    parts = [f"{k}={v}" for k, v in counts.items() if v is not None]
    return ", ".join(parts) if parts else "n/a"
