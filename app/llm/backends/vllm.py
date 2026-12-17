"""vLLM serving backend tailored for Kaggle 2x T4 (compute capability 7.5, float16)."""

from __future__ import annotations

import importlib.metadata
import json
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from app.config import AppConfig
from app.llm.backends.base import (
    BackendStartupError,
    LLMBackend,
    detect_gpus,
    wait_for_server_ready,
)

logger = logging.getLogger("explainer.llm.vllm")


def _parse_version(ver_str: str) -> tuple[int, ...]:
    nums: list[int] = []
    for part in ver_str.split("+")[0].split("."):
        digits = "".join(ch for ch in part if ch.isdigit())
        nums.append(int(digits) if digits else 0)
    return tuple(nums)


def _check_vllm_installed(min_version: str) -> tuple[bool, str]:
    try:
        installed = importlib.metadata.version("vllm")
    except importlib.metadata.PackageNotFoundError:
        return False, "vllm package is not installed"

    if _parse_version(installed) < _parse_version(min_version):
        return (
            False,
            f"installed vllm=={installed} is older than required >={min_version} for Qwen3_5ForConditionalGeneration",
        )
    return True, installed


def _tail_file(path: Path, n: int = 35) -> str:
    if not path.exists():
        return ""
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    # Filter out repetitive dtype cast warnings so real traceback/error lines stay visible
    non_cast = [ln for ln in lines if "Attempted to load weight" not in ln]
    selected = non_cast if non_cast else lines
    return "\n".join(selected[-n:])


def _detect_checkpoint_quant(model_ref: str, hf_cache: Path) -> str | None:
    """Inspect cached config.json (if local) to detect awq/gptq/compressed-tensors."""
    candidates: list[Path] = []
    local = Path(model_ref)
    if local.exists():
        candidates.append(local / "config.json")
    hub_slug = f"models--{model_ref.replace('/', '--')}"
    snap_root = hf_cache / "hub" / hub_slug / "snapshots"
    if snap_root.exists():
        for snap in snap_root.iterdir():
            if (snap / "config.json").exists():
                candidates.append(snap / "config.json")
                break
    for cfg_path in candidates:
        try:
            data = json.loads(cfg_path.read_text(encoding="utf-8"))
            qcfg = data.get("quantization_config") or {}
            qmethod = str(qcfg.get("quant_method", "")).lower()
            if qmethod in {"awq", "gptq", "compressed-tensors", "bitsandbytes"}:
                return qmethod
        except Exception:
            pass
    lowered = model_ref.lower()
    if "awq" in lowered:
        return "awq"
    if "gptq" in lowered:
        return "gptq"
    if "bnb" in lowered:
        return "bitsandbytes"
    return None


class VLLMBackend(LLMBackend):
    """Launch vLLM OpenAI API server with 2x T4 float16 and automatic cpu_offload_gb retry."""

    name = "vllm"

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self.proc: subprocess.Popen[Any] | None = None
        self.log_path = config.paths.logs / "vllm_server.log"

    def _resolve_target_models(self, is_turing: bool) -> list[str]:
        """Determine candidate model IDs for vLLM (4-bit AWQ/GPTQ preferred on T4)."""
        if self.config.model_local_path and Path(self.config.model_local_path).exists():
            return [self.config.model_local_path]
        if self.config.model_id == "Qwen/Qwen3.8-27B":
            # On T4 (SM 7.5), try primary downloaded AWQ first; avoid downloading 3 extra 18GB repos before falling back to llama.cpp
            if is_turing:
                return [self.config.awq_id]
            candidates = [self.config.awq_id] + list(self.config.awq_fallback_ids)
            return list(dict.fromkeys(c for c in candidates if c))
        return [self.config.model_id]

    def _supported_cli_flags(self) -> set[str]:
        """Inspect vllm api_server --help flags so optional flags never crash across versions."""
        try:
            res = subprocess.run(
                [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--help"],
                capture_output=True,
                text=True,
                timeout=90,
                check=False,
            )
            help_text = res.stdout + "\n" + res.stderr
            flags: set[str] = set()
            for flag in (
                "--disable-custom-all-reduce",
                "--language-model-only",
                "--skip-mm-profiling",
                "--limit-mm-per-prompt",
                "--max-num-seqs",
                "--max-num-batched-tokens",
            ):
                if flag in help_text:
                    flags.add(flag)
            return flags
        except Exception:
            return set()

    def _try_upgrade_vllm(self) -> None:
        min_ver = self.config.min_vllm_version
        logger.info("Attempting to install/upgrade vllm>=%s into temp cache...", min_ver)
        env = os.environ.copy()
        env.update(self.config.extra_env)
        uv_bin = shutil.which("uv")
        cmd = (
            [uv_bin, "pip", "install", "--system", f"vllm>={min_ver}"]
            if uv_bin
            else [sys.executable, "-m", "pip", "install", "-U", f"vllm>={min_ver}"]
        )
        try:
            subprocess.run(cmd, env=env, check=True, timeout=600)
        except Exception as exc:
            logger.warning("Could not auto-install/upgrade vllm>=%s: %s", min_ver, exc)

    def start(self) -> None:
        gpus = detect_gpus()
        if not gpus:
            raise BackendStartupError("No NVIDIA GPUs detected via nvidia-smi for vLLM.")

        ok_ver, ver_msg = _check_vllm_installed(self.config.min_vllm_version)
        if not ok_ver:
            logger.warning("vLLM check failed: %s", ver_msg)
            self._try_upgrade_vllm()
            ok_ver, ver_msg = _check_vllm_installed(self.config.min_vllm_version)
            if not ok_ver:
                raise BackendStartupError(ver_msg)

        is_turing = any(g.sm_tuple < (8, 0) for g in gpus)
        vcfg = self.config.serving.get("vllm", {})
        tp_size = min(int(vcfg.get("tensor_parallel_size", 2)), len(gpus))
        dtype = "float16" if is_turing else str(vcfg.get("dtype", "float16"))

        max_len = int(vcfg.get("max_model_len", self.config.context_length))
        gpu_util = float(vcfg.get("gpu_memory_utilization", 0.88))
        offload_gb = int(vcfg.get("cpu_offload_gb_fallback", 8))

        supported_flags = self._supported_cli_flags()
        candidates = self._resolve_target_models(is_turing=is_turing)
        errors: list[str] = []

        for model_ref in candidates:
            qmethod = _detect_checkpoint_quant(model_ref, self.config.paths.hf_cache)
            attempts = [0, offload_gb]
            for cpu_offload in attempts:
                if qmethod == "bitsandbytes":
                    parallel_flags = ["--pipeline-parallel-size", str(tp_size)]
                else:
                    parallel_flags = ["--tensor-parallel-size", str(tp_size)]

                cmd = [
                    sys.executable,
                    "-m",
                    "vllm.entrypoints.openai.api_server",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(self.config.llm_port),
                    "--model",
                    model_ref,
                    "--served-model-name",
                    model_ref,
                    "--dtype",
                    dtype,
                    "--max-model-len",
                    str(max_len),
                    "--gpu-memory-utilization",
                    str(gpu_util),
                    *parallel_flags,
                ]
                if vcfg.get("enable_prefix_caching", True):
                    cmd.append("--enable-prefix-caching")
                if vcfg.get("enforce_eager", True):
                    cmd.append("--enforce-eager")
                if tp_size > 1 and "--disable-custom-all-reduce" in supported_flags:
                    cmd.append("--disable-custom-all-reduce")
                if not self.config.pipeline.get("enable_vision_review", False):
                    if "--language-model-only" in supported_flags:
                        cmd.append("--language-model-only")
                    elif "--skip-mm-profiling" in supported_flags:
                        cmd.append("--skip-mm-profiling")
                    if "--limit-mm-per-prompt" in supported_flags:
                        cmd.extend(["--limit-mm-per-prompt", '{"image":0,"video":0}'])
                if "--max-num-seqs" in supported_flags:
                    cmd.extend(["--max-num-seqs", "4"])
                if "--max-num-batched-tokens" in supported_flags:
                    cmd.extend(["--max-num-batched-tokens", "2048"])
                if cpu_offload > 0:
                    cmd.extend(["--cpu-offload-gb", str(cpu_offload)])
                if qmethod and qmethod not in {"compressed-tensors"}:
                    cmd.extend(["--quantization", qmethod])
                if qmethod == "bitsandbytes":
                    cmd.extend(["--load-format", "bitsandbytes"])
                reasoning_parser = str(vcfg.get("reasoning_parser", "")).strip()
                if reasoning_parser:
                    cmd.extend(["--reasoning-parser", reasoning_parser])

                env = os.environ.copy()
                env.update(self.config.extra_env)
                env["VLLM_USE_FLASHINFER_SAMPLER"] = "0"
                env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
                # Prevent 2x T4 PCIe NCCL P2P deadlocks on Kaggle containers
                if tp_size > 1:
                    env["NCCL_P2P_DISABLE"] = "1"
                    env["NCCL_IB_DISABLE"] = "1"
                    env["NCCL_SHM_DISABLE"] = "1"
                    env["NCCL_CUMEM_ENABLE"] = "0"
                    env["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

                logger.info(
                    "Starting vLLM (%s) for model=%s cpu_offload_gb=%s (NCCL_P2P_DISABLE=%s)...",
                    ver_msg,
                    model_ref,
                    cpu_offload,
                    env.get("NCCL_P2P_DISABLE", "0"),
                )
                with self.log_path.open("w", encoding="utf-8") as log_fh:
                    self.proc = subprocess.Popen(
                        cmd,
                        stdout=log_fh,
                        stderr=subprocess.STDOUT,
                        env=env,
                    )

                ready = wait_for_server_ready(
                    self.config.llm_base_url,
                    timeout_seconds=int(self.config.serving.get("health_timeout_seconds", 480)),
                    proc=self.proc,
                    log_path=self.log_path,
                    log_prefix="[vllm]",
                )
                if ready:
                    self.served_model_id = model_ref
                    self.details = f"vLLM {ver_msg} | {model_ref} | TP={tp_size} | dtype={dtype} | cpu_offload={cpu_offload}GB"
                    logger.info("vLLM server ready: %s", self.details)
                    return

                tail = _tail_file(self.log_path)
                self.stop()
                reason = f"model={model_ref} cpu_offload={cpu_offload}GB failed. Log tail:\n{tail}"
                logger.warning("vLLM attempt failed: %s", reason)
                errors.append(reason)

                # Don't retry cpu_offload if error was clearly kernel/architecture incompatibility
                lower_tail = tail.lower()
                if (
                    "compute capability" in lower_tail
                    or "architecture" in lower_tail and "not supported" in lower_tail
                    or "no module named" in lower_tail
                    or ("bfloat16" in lower_tail and ("error" in lower_tail or "exception" in lower_tail))
                ):
                    break

        raise BackendStartupError("vLLM failed all attempts:\n" + "\n---\n".join(errors[-2:]))

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def is_alive(self) -> bool:
        return self.proc is not None and self.proc.poll() is None
