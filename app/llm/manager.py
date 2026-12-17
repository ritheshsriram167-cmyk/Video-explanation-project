"""Auto-selecting LLM backend manager with ordered fallback and startup tok/s probe."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.config import AppConfig
from app.llm.backends.base import BackendStartupError, LLMBackend
from app.llm.backends.llamacpp import LlamaCppBackend
from app.llm.backends.mock import MockLLMBackend
from app.llm.backends.transformers_bnb import TransformersBnbBackend
from app.llm.backends.vllm import VLLMBackend
from app.llm.client import LLMClient

logger = logging.getLogger("explainer.llm.manager")


@dataclass
class BackendStatus:
    active_backend: str = "none"
    served_model_id: str = ""
    details: str = ""
    tokens_per_second: float = 0.0
    supports_vision: bool = False
    fallback_reasons: list[str] = field(default_factory=list)


class LLMManager:
    """Starts the highest-priority working backend on localhost:8000 and keeps it warm."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.backend: LLMBackend | None = None
        self.status = BackendStatus()
        self.client = LLMClient(config)

    def _build_backend(self, name: str) -> LLMBackend:
        mapping: dict[str, type[LLMBackend]] = {
            "vllm": VLLMBackend,
            "llamacpp": LlamaCppBackend,
            "transformers_bnb": TransformersBnbBackend,
            "mock": MockLLMBackend,
        }
        cls = mapping.get(name)
        if cls is None:
            raise ValueError(f"Unknown backend '{name}'")
        return cls(self.config)

    def start(self) -> BackendStatus:
        if not self.config.mock_llm:
            try:
                ids = self.client.check_models()
                if ids:
                    bench = self.client.benchmark_tokens_per_sec()
                    self.status = BackendStatus(
                        active_backend="existing",
                        served_model_id=self.client.model_name,
                        details=f"Adopted already-running LLM server on :{self.config.llm_port}",
                        tokens_per_second=round(bench.tokens_per_second, 2),
                        supports_vision=bool(self.config.pipeline.get("enable_vision_review", False)),
                        fallback_reasons=[],
                    )
                    logger.info(
                        "Adopted live LLM server on port %s (%s | %.2f tok/s)",
                        self.config.llm_port,
                        self.status.served_model_id,
                        self.status.tokens_per_second,
                    )
                    return self.status
            except Exception:
                pass

        order = ["mock"] if self.config.mock_llm else list(self.config.backend_priority)
        reasons: list[str] = []

        for idx, backend_name in enumerate(order):
            logger.info("Trying LLM backend: %s", backend_name)
            backend = self._build_backend(backend_name)
            has_fallback = idx < len(order) - 1
            try:
                backend.start()
                self.client.set_model_name(backend.served_model_id or self.config.model_id)
                bench = self.client.benchmark_tokens_per_sec()
                if (
                    backend_name == "llamacpp"
                    and has_fallback
                    and not self.config.mock_llm
                    and bench.tokens_per_second < 0.75
                ):
                    raise BackendStartupError(
                        f"llamacpp throughput too low ({bench.tokens_per_second:.2f} tok/s < 0.75 tok/s); "
                        "falling back to next backend."
                    )
                self.backend = backend
                self.status = BackendStatus(
                    active_backend=backend.name,
                    served_model_id=self.client.model_name,
                    details=backend.details,
                    tokens_per_second=round(bench.tokens_per_second, 2),
                    supports_vision=backend.supports_vision,
                    fallback_reasons=reasons,
                )
                logger.info(
                    "Health check passed (%s): %.2f tok/s | model=%s",
                    backend.name,
                    self.status.tokens_per_second,
                    self.status.served_model_id,
                )
                return self.status
            except BackendStartupError as exc:
                msg = f"[{backend_name}] {exc}"
                reasons.append(msg)
                logger.warning("Backend %s failed; falling back. Reason: %s", backend_name, msg)
                backend.stop()
            except Exception as exc:
                msg = f"[{backend_name}] Unexpected error: {exc}"
                reasons.append(msg)
                logger.exception("Backend %s crashed during startup.", backend_name)
                backend.stop()

        raise RuntimeError(
            "All LLM backends failed to start:\n" + "\n\n".join(reasons)
        )

    def stop(self) -> None:
        if self.backend is not None:
            self.backend.stop()
            self.backend = None
