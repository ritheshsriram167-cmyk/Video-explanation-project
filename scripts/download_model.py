"""Fast parallel Hugging Face & Kokoro TTS downloader storing assets inside Kaggle temp space."""

from __future__ import annotations

import argparse
import logging
import os
import urllib.request
from pathlib import Path

from huggingface_hub import snapshot_download

from app.config import AppConfig, load_config

logger = logging.getLogger("explainer.download")

ALLOW_MODEL_PATTERNS = [
    "*.json",
    "*.safetensors",
    "*.py",
    "*.model",
    "*.txt",
    "*.tiktoken",
    "tokenizer*",
    "*.md",
]


def _already_cached(hub_dir: Path, repo_id: str) -> bool:
    slug = f"models--{repo_id.replace('/', '--')}"
    snap_dir = hub_dir / slug / "snapshots"
    if not snap_dir.exists():
        return False
    for snap in snap_dir.iterdir():
        if snap.is_dir() and any(snap.glob("*.safetensors")):
            return True
        if snap.is_dir() and any(snap.glob("*.gguf")):
            return True
    return False


def download_hf_weights(config: AppConfig) -> Path | None:
    """Download target 4-bit checkpoint into temp hf_cache using hf_transfer."""
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
    hub_dir = config.paths.hf_cache / "hub"
    hub_dir.mkdir(parents=True, exist_ok=True)

    if config.model_local_path and Path(config.model_local_path).exists():
        logger.info("Using MODEL_LOCAL_PATH=%s; skipping Hugging Face download.", config.model_local_path)
        return Path(config.model_local_path)

    # For default Qwen/Qwen3.8-27B, prefetch the 4-bit AWQ snapshot (~18 GB) so T4s don't waste 55 GB disk
    target_repo = (
        config.awq_id
        if config.model_id == "Qwen/Qwen3.8-27B" and "vllm" in config.backend_priority
        else config.model_id
    )

    if _already_cached(hub_dir, target_repo):
        logger.info("Model snapshot '%s' already cached in %s; skipping download.", target_repo, hub_dir)
        return hub_dir

    token = os.environ.get("HF_TOKEN") or None
    logger.info("Downloading '%s' into %s (hf_transfer=1)...", target_repo, hub_dir)
    path = snapshot_download(
        repo_id=target_repo,
        cache_dir=str(hub_dir),
        allow_patterns=ALLOW_MODEL_PATTERNS,
        token=token,
    )
    logger.info("Model snapshot ready at %s", path)
    return Path(path)


def download_kokoro_assets(config: AppConfig) -> None:
    """Pre-fetch Kokoro ONNX & voices into temp tools/kokoro/."""
    if not config.tts.get("enabled_by_default", True):
        return
    kokoro_dir = config.paths.tools / "kokoro"
    kokoro_dir.mkdir(parents=True, exist_ok=True)

    targets = [
        (str(config.tts["kokoro_model_url"]), kokoro_dir / "kokoro-v1.0.onnx"),
        (str(config.tts["kokoro_voices_url"]), kokoro_dir / "voices-v1.0.bin"),
    ]
    for url, dest in targets:
        if dest.exists() and dest.stat().st_size > 100_000:
            continue
        tmp = dest.with_suffix(dest.suffix + ".part")
        logger.info("Downloading TTS asset %s -> %s", url, dest)
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(dest)


def download_all_assets(config: AppConfig) -> None:
    download_hf_weights(config)
    download_kokoro_assets(config)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    parser = argparse.ArgumentParser(description="Pre-download model & TTS weights into temp space")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    download_all_assets(cfg)


if __name__ == "__main__":
    main()
