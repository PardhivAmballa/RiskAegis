"""Shared success/failure reporting for RiskAegis command-line entry points.

Every pipeline script (training, evaluation, ablation, explainability) runs its
work through :func:`run_task`, which never raises for ordinary failures and
instead returns a small status dictionary. :func:`report_status` then prints a
single concise line on success, or the error and full traceback on stderr on
failure, and returns the process exit code. Detailed results are written to
``models/`` and ``reports/`` by the task itself, not dumped to stdout.
"""

from __future__ import annotations

import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Callable


# Runs one pipeline step and captures its outcome as a status dictionary instead of raising.
# Callers and tests can read status["status"], status["summary"] and status["error"].
def run_task(
    task: str,
    func: Callable[..., Any],
    *args: Any,
    summarize: Callable[[Any], dict[str, Any]] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Run ``func`` and return ``{"task", "status", "duration_seconds", ...}``.

    On success the dictionary holds ``result`` (the function's return value)
    and, when ``summarize`` is given, a compact ``summary``. On failure it holds
    ``error`` (one line) and ``traceback`` (full text). ``KeyboardInterrupt``
    and ``SystemExit`` are not caught.
    """
    start = time.perf_counter()
    try:
        result = func(*args, **kwargs)
        summary = summarize(result) if summarize is not None else {}
    except Exception as exc:  # noqa: BLE001 - every failure is reported the same way
        return {
            "task": task,
            "status": "failed",
            "duration_seconds": round(time.perf_counter() - start, 3),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    return {
        "task": task,
        "status": "success",
        "duration_seconds": round(time.perf_counter() - start, 3),
        "summary": summary,
        "result": result,
    }


# Prints one success line to stdout, or the error plus traceback to stderr, and returns the exit code.
# Used by each script's main() so the console stays short when everything works.
def report_status(status: dict[str, Any], success_message: str) -> int:
    """Print a concise outcome for ``status`` and return 0 (success) or 1 (failure)."""
    if status.get("status") == "success":
        print(f"{success_message} ({status['duration_seconds']:.1f}s)")
        return 0
    print(
        f"[{status.get('task', 'task')}] FAILED after "
        f"{status.get('duration_seconds', 0.0):.1f}s: {status.get('error', 'unknown error')}",
        file=sys.stderr,
    )
    if status.get("traceback"):
        print(status["traceback"], file=sys.stderr, end="")
    return 1


# Writes a JSON report, creating its parent folders first so a fresh checkout never fails.
# Returns the written path so callers can list their outputs.
def write_json_report(path: Path, data: Any) -> Path:
    """Write ``data`` as indented JSON to ``path`` after creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return path


# Sends progress messages to stderr only when --verbose is passed, keeping stdout to one line.
# Warnings and errors are always shown.
def configure_logging(verbose: bool) -> None:
    """Route ``riskaegis.*`` log records to stderr at INFO (verbose) or WARNING level."""
    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="[%(name)s] %(message)s",
        stream=sys.stderr,
        force=True,
    )
