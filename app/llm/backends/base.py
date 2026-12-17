"""Base backend interface, GPU telemetry via nvidia-smi, and server readiness probes."""

from __future__ import annotations

import logging
import subprocess
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import httpx

logger = logging.getLogger("explainer.llm")


class BackendStartupError(RuntimeError):
    """Raised when a serving backend cannot start and fallback should occur."""


@dataclass
class GPUInfo:
    index: int
    name: str
    memory_total_mb: int
    memory_used_mb: int
    memory_free_mb: int
    compute_capability: str

    @property
    def sm_tuple(self) -> tuple[int, int]:
        try:
            major, minor = self.compute_capability.strip().split(".")[:2]
            return int(major), int(minor)
        except Exception:
            return (0, 0)


def detect_gpus() -> list[GPUInfo]:
    """Query local NVIDIA GPUs via nvidia-smi without importing torch."""
    cmd = [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total,memory.used,memory.free,compute_cap",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return []
        gpus: list[GPUInfo] = []
        for line in proc.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) < 6:
                continue
            gpus.append(
                GPUInfo(
                    index=int(parts[0]),
                    name=parts[1],
                    memory_total_mb=int(float(parts[2])),
                    memory_used_mb=int(float(parts[3])),
                    memory_free_mb=int(float(parts[4])),
                    compute_capability=parts[5],
                )
            )
        return gpus
    except Exception:
        return []


def wait_for_server_ready(
    base_url: str,
    timeout_seconds: int = 600,
    proc: subprocess.Popen[Any] | None = None,
    poll_interval: float = 2.0,
) -> bool:
    """Poll OpenAI /v1/models (and /health) until server responds 200 or process exits."""
    deadline = time.monotonic() + timeout_seconds
    models_url = f"{base_url.rstrip('/')}/models"
    root_health = base_url.rstrip("/").removesuffix("/v1") + "/health"

    with httpx.Client(timeout=5.0) as client:
        while time.monotonic() < deadline:
            if proc is not None and proc.poll() is not None:
                return False
            for url in (models_url, root_health):
                try:
                    resp = client.get(url)
                    if resp.status_code == 200:
                        if url == models_url:
                            return True
                        # /health 200 -> also verify /v1/models responds
                        m_resp = client.get(models_url)
                        if m_resp.status_code == 200:
                            return True
                except Exception:
                    pass
            time.sleep(poll_interval)
    return False


class LLMBackend(ABC):
    """Abstract local LLM OpenAI-compatible serving backend."""

    name: str = "base"
    supports_vision: bool = False

    def __init__(self) -> None:
        self.served_model_id: str = ""
        self.details: str = ""

    @abstractmethod
    def start(self) -> None:
        """Start the serving backend on config.llm_port."""

    @abstractmethod
    def stop(self) -> None:
        """Stop the serving backend cleanly."""

    @abstractmethod
    def is_alive(self) -> bool:
        """Return True if the server process/thread is running."""
