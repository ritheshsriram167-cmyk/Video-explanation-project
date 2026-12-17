"""Structured pipeline event emitter and cancellation primitives."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

STAGES = [
    "Planning",
    "Writing",
    "Static check",
    "Draft render",
    "Fixing",
    "Layout lint",
    "Narration",
    "Final render",
    "Assembling",
    "Done",
]


class CancellationError(InterruptedError):
    """Raised when the user cancels a running video generation job."""


@dataclass
class PipelineEvent:
    """Structured progress update sent to UI and job log."""

    stage: str
    progress: float  # 0.0 .. 1.0
    message: str
    job_id: str = ""
    token_chunk: str = ""
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).strftime("%H:%M:%S")
    )


class EventEmitter:
    """Thread-safe event broadcaster writing to UI callbacks and job log.txt."""

    def __init__(
        self,
        job_id: str = "",
        log_file: Path | None = None,
        callback: Callable[[PipelineEvent], None] | None = None,
    ) -> None:
        self.job_id = job_id
        self.log_file = log_file
        self.callback = callback
        self._lock = threading.Lock()

    def emit(
        self,
        stage: str,
        progress: float,
        message: str,
        token_chunk: str = "",
    ) -> PipelineEvent:
        ev = PipelineEvent(
            stage=stage,
            progress=max(0.0, min(1.0, float(progress))),
            message=message,
            job_id=self.job_id,
            token_chunk=token_chunk,
        )
        with self._lock:
            if self.log_file is not None and message:
                self.log_file.parent.mkdir(parents=True, exist_ok=True)
                with self.log_file.open("a", encoding="utf-8") as fh:
                    fh.write(f"[{ev.timestamp}] [{ev.stage}] ({int(ev.progress * 100)}%) {ev.message}\n")
            if self.callback is not None:
                try:
                    self.callback(ev)
                except Exception:
                    pass
        return ev


def check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise CancellationError("Job cancelled by user.")
