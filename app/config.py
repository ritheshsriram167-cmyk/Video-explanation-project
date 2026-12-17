"""Configuration loader and Kaggle temporary-space path resolution."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class StoragePaths:
    """Resolved runtime paths anchored inside temporary storage."""

    temp_root: Path
    namespace_root: Path
    hf_cache: Path
    tools: Path
    scratch: Path
    videos: Path
    exports: Path
    offload: Path
    pip_cache: Path
    uv_cache: Path
    logs: Path
    working_root: Path
    is_kaggle_temp: bool


@dataclass
class AppConfig:
    """Full typed application configuration."""

    raw: dict[str, Any]
    paths: StoragePaths
    app_name: str
    host: str
    ui_port: int
    llm_port: int
    share_gradio: bool
    cloudflared_fallback: bool
    mock_llm: bool
    model_id: str
    model_local_path: str
    awq_id: str
    awq_fallback_ids: list[str]
    gguf_id: str
    gguf_file: str
    gguf_mmproj_file: str
    gguf_fallback_id: str
    gguf_fallback_file: str
    bnb_id: str
    planner_enable_thinking: bool
    planner_reasoning_effort: str
    writer_enable_thinking: bool
    fixer_enable_thinking: bool
    max_tokens_planner: int
    max_tokens_writer: int
    max_tokens_fixer: int
    temperature_planner: float
    temperature_writer: float
    temperature_fixer: float
    backend_priority: list[str]
    min_vllm_version: str
    context_length: int
    serving: dict[str, Any]
    pipeline: dict[str, Any]
    tts: dict[str, Any]
    max_videos: int
    max_storage_gb: float
    extra_env: dict[str, str] = field(default_factory=dict)

    @property
    def llm_base_url(self) -> str:
        return f"http://127.0.0.1:{self.llm_port}/v1"

    @property
    def effective_model_ref(self) -> str:
        """Return local path override if present, otherwise configured model ID."""
        if self.model_local_path and Path(self.model_local_path).exists():
            return self.model_local_path
        return self.model_id


def _is_writable_dir(path: Path) -> bool:
    try:
        path.mkdir(parents=True, exist_ok=True)
        probe = path / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        return True
    except OSError:
        return False


def resolve_temp_root(candidates: list[str]) -> tuple[Path, bool]:
    """Select Kaggle temporary storage first, then /tmp, then local temp_workspace."""
    env_temp = os.environ.get("TEMP_ROOT", "").strip()
    if env_temp:
        target = Path(env_temp)
        if _is_writable_dir(target):
            return target, str(target).startswith("/kaggle/temp")

    # On Kaggle, /kaggle exists even if /kaggle/temp has not been created yet.
    if Path("/kaggle").exists() and _is_writable_dir(Path("/kaggle/temp")):
        return Path("/kaggle/temp"), True

    for cand in candidates:
        cand_path = Path(cand)
        if os.name == "nt" and cand.startswith("/"):
            continue
        if _is_writable_dir(cand_path):
            return cand_path, str(cand_path).startswith("/kaggle/temp")

    local_temp = REPO_ROOT / "temp_workspace"
    local_temp.mkdir(parents=True, exist_ok=True)
    return local_temp, False


def build_storage_paths(cfg_raw: dict[str, Any]) -> StoragePaths:
    """Create and return all subdirectories inside temporary storage."""
    storage_cfg = cfg_raw.get("storage", {})
    candidates = list(storage_cfg.get("temp_root_candidates", ["/kaggle/temp", "/tmp"]))
    temp_root, is_kaggle_temp = resolve_temp_root(candidates)
    namespace = str(storage_cfg.get("namespace", "explainer"))
    ns_root = temp_root / namespace

    paths = StoragePaths(
        temp_root=temp_root,
        namespace_root=ns_root,
        hf_cache=ns_root / str(storage_cfg.get("hf_cache_subdir", "hf")),
        tools=ns_root / str(storage_cfg.get("tools_subdir", "tools")),
        scratch=ns_root / str(storage_cfg.get("scratch_subdir", "scratch")),
        videos=ns_root / str(storage_cfg.get("videos_subdir", "videos")),
        exports=ns_root / str(storage_cfg.get("exports_subdir", "exports")),
        offload=ns_root / str(storage_cfg.get("offload_subdir", "offload")),
        pip_cache=ns_root / str(storage_cfg.get("pip_cache_subdir", "pip_cache")),
        uv_cache=ns_root / str(storage_cfg.get("uv_cache_subdir", "uv_cache")),
        logs=REPO_ROOT / "logs",
        working_root=Path("/kaggle/working") if Path("/kaggle/working").exists() else REPO_ROOT,
        is_kaggle_temp=is_kaggle_temp,
    )

    for folder in (
        paths.namespace_root,
        paths.hf_cache,
        paths.tools,
        paths.scratch,
        paths.videos,
        paths.exports,
        paths.offload,
        paths.pip_cache,
        paths.uv_cache,
        paths.logs,
    ):
        folder.mkdir(parents=True, exist_ok=True)

    return paths


def apply_temp_env(paths: StoragePaths) -> dict[str, str]:
    """Export environment variables so HF, Torch, pip, uv, and tmp stay in temp space."""
    env_map = {
        "HF_HOME": str(paths.hf_cache),
        "HF_HUB_CACHE": str(paths.hf_cache / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(paths.hf_cache / "hub"),
        "TRANSFORMERS_CACHE": str(paths.hf_cache / "hub"),
        "TORCH_HOME": str(paths.tools / "torch"),
        "UV_CACHE_DIR": str(paths.uv_cache),
        "PIP_CACHE_DIR": str(paths.pip_cache),
        "TMPDIR": str(paths.scratch),
        "TEMP": str(paths.scratch),
        "TMP": str(paths.scratch),
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
    Path(env_map["HF_HUB_CACHE"]).mkdir(parents=True, exist_ok=True)
    Path(env_map["TORCH_HOME"]).mkdir(parents=True, exist_ok=True)
    for key, value in env_map.items():
        os.environ[key] = value
    return env_map


def _env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() in {"1", "true", "yes", "on"}


def load_config(config_path: Path | str | None = None) -> AppConfig:
    """Load config.yaml and apply runtime environment variable overrides."""
    path = Path(config_path) if config_path else (REPO_ROOT / "config.yaml")
    with path.open("r", encoding="utf-8") as fh:
        raw: dict[str, Any] = yaml.safe_load(fh) or {}

    paths = build_storage_paths(raw)
    extra_env = apply_temp_env(paths)

    app_cfg = raw.get("app", {})
    storage_cfg = raw.get("storage", {})
    model_cfg = raw.get("model", {})
    serving_cfg = raw.get("serving", {})
    pipeline_cfg = raw.get("pipeline", {})
    tts_cfg = raw.get("tts", {})

    model_id = os.environ.get("MODEL_ID", "").strip() or str(model_cfg.get("id", "Qwen/Qwen3.8-27B"))
    model_local_path = os.environ.get("MODEL_LOCAL_PATH", "").strip() or str(model_cfg.get("local_path", ""))
    ui_port = int(os.environ.get("UI_PORT", app_cfg.get("ui_port", 7860)))
    llm_port = int(os.environ.get("LLM_PORT", app_cfg.get("llm_port", 8000)))
    mock_llm = _env_bool("MOCK_LLM", bool(app_cfg.get("mock_llm", False)))

    return AppConfig(
        raw=raw,
        paths=paths,
        app_name=str(app_cfg.get("name", "Qwen3.8 Explainer Studio")),
        host=str(app_cfg.get("host", "0.0.0.0")),
        ui_port=ui_port,
        llm_port=llm_port,
        share_gradio=_env_bool("SHARE_GRADIO", bool(app_cfg.get("share_gradio", True))),
        cloudflared_fallback=bool(app_cfg.get("cloudflared_fallback", True)),
        mock_llm=mock_llm,
        model_id=model_id,
        model_local_path=model_local_path,
        awq_id=os.environ.get("AWQ_MODEL_ID", "").strip() or str(model_cfg.get("awq_id", "cyankiwi/Qwen3.8-27B-AWQ-INT4")),
        awq_fallback_ids=list(model_cfg.get("awq_fallback_ids", [])),
        gguf_id=os.environ.get("GGUF_MODEL_ID", "").strip() or str(model_cfg.get("gguf_id", "unsloth/Qwen3.8-27B-GGUF")),
        gguf_file=os.environ.get("GGUF_FILE", "").strip() or str(model_cfg.get("gguf_file", "Qwen3.8-27B-UD-Q4_K_M.gguf")),
        gguf_mmproj_file=str(model_cfg.get("gguf_mmproj_file", "mmproj-F16.gguf")),
        gguf_fallback_id=str(model_cfg.get("gguf_fallback_id", "Abiray/Qwen3.8-27B-Q4_K_M-GGUF")),
        gguf_fallback_file=str(model_cfg.get("gguf_fallback_file", "Qwen3.8-27B-Q4_K_M.gguf")),
        bnb_id=os.environ.get("BNB_MODEL_ID", "").strip() or str(model_cfg.get("bnb_id", "unsloth/Qwen3.8-27B-unsloth-bnb-4bit")),
        planner_enable_thinking=bool(model_cfg.get("planner_enable_thinking", True)),
        planner_reasoning_effort=str(model_cfg.get("planner_reasoning_effort", "medium")),
        writer_enable_thinking=bool(model_cfg.get("writer_enable_thinking", False)),
        fixer_enable_thinking=bool(model_cfg.get("fixer_enable_thinking", False)),
        max_tokens_planner=int(model_cfg.get("max_tokens_planner", 3072)),
        max_tokens_writer=int(model_cfg.get("max_tokens_writer", 4096)),
        max_tokens_fixer=int(model_cfg.get("max_tokens_fixer", 4096)),
        temperature_planner=float(model_cfg.get("temperature_planner", 0.4)),
        temperature_writer=float(model_cfg.get("temperature_writer", 0.2)),
        temperature_fixer=float(model_cfg.get("temperature_fixer", 0.15)),
        backend_priority=list(serving_cfg.get("backend_priority", ["vllm", "llamacpp", "transformers_bnb"])),
        min_vllm_version=str(serving_cfg.get("min_vllm_version", "0.17.0")),
        context_length=int(serving_cfg.get("context_length", 8192)),
        serving=serving_cfg,
        pipeline=pipeline_cfg,
        tts=tts_cfg,
        max_videos=int(storage_cfg.get("max_videos", 20)),
        max_storage_gb=float(storage_cfg.get("max_storage_gb", 6.0)),
        extra_env=extra_env,
    )
