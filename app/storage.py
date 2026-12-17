"""Temporary-space scanner, output bundle storage, retention, and zip export."""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.config import StoragePaths


def human_bytes(num_bytes: int) -> str:
    """Format byte counts in human-readable IEC units."""
    value = float(max(0, num_bytes))
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if value < 1024.0 or unit == "TB":
            if unit == "B":
                return f"{int(value)} B"
            return f"{value:.2f} {unit}"
        value /= 1024.0
    return f"{num_bytes} B"


def dir_stats(path: Path, max_depth: int = 2) -> tuple[int, int, list[dict[str, Any]]]:
    """Return (total_bytes, file_count, top_items) for a directory without following symlinks."""
    if not path.exists():
        return 0, 0, []

    total_bytes = 0
    file_count = 0
    child_sizes: dict[str, int] = {}

    for root_dir in [path]:
        stack: list[tuple[Path, int]] = [(root_dir, 0)]
        while stack:
            current, depth = stack.pop()
            try:
                entries = list(current.iterdir())
            except OSError:
                continue
            for entry in entries:
                try:
                    if entry.is_symlink():
                        continue
                    if entry.is_file():
                        size = entry.stat().st_size
                        total_bytes += size
                        file_count += 1
                        rel = entry.relative_to(path)
                        top_key = rel.parts[0] if rel.parts else entry.name
                        child_sizes[top_key] = child_sizes.get(top_key, 0) + size
                    elif entry.is_dir():
                        stack.append((entry, depth + 1))
                except OSError:
                    continue

    items = [
        {"name": name, "size_bytes": sz, "size_human": human_bytes(sz)}
        for name, sz in sorted(child_sizes.items(), key=lambda kv: kv[1], reverse=True)[:12]
    ]
    return total_bytes, file_count, items


@dataclass
class TempSpaceReport:
    """Snapshot of Kaggle temporary space vs working directory usage."""

    temp_root: str
    namespace_root: str
    is_kaggle_temp: bool
    disk_total_bytes: int
    disk_used_bytes: int
    disk_free_bytes: int
    working_root: str
    working_used_bytes: int
    working_free_bytes: int
    categories: list[dict[str, Any]]
    models_detected: list[str]
    videos_count: int
    videos_total_bytes: int
    scanned_at: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "temp_root": self.temp_root,
            "namespace_root": self.namespace_root,
            "is_kaggle_temp": self.is_kaggle_temp,
            "disk_total_human": human_bytes(self.disk_total_bytes),
            "disk_used_human": human_bytes(self.disk_used_bytes),
            "disk_free_human": human_bytes(self.disk_free_bytes),
            "working_root": self.working_root,
            "working_used_human": human_bytes(self.working_used_bytes),
            "working_free_human": human_bytes(self.working_free_bytes),
            "categories": self.categories,
            "models_detected": self.models_detected,
            "videos_count": self.videos_count,
            "videos_total_human": human_bytes(self.videos_total_bytes),
            "scanned_at": self.scanned_at,
        }


def _detect_cached_models(paths: StoragePaths) -> list[str]:
    """Scan HF cache and tools folder for downloaded weights/binaries."""
    found: list[str] = []
    hub_dir = paths.hf_cache / "hub"
    if hub_dir.exists():
        for entry in sorted(hub_dir.iterdir()):
            if entry.is_dir() and entry.name.startswith("models--"):
                sz, files, _ = dir_stats(entry)
                repo_name = entry.name[len("models--") :].replace("--", "/")
                found.append(f"{repo_name} ({human_bytes(sz)}, {files} files)")
    # Also scan direct GGUF / ONNX files under hf_cache or tools
    for root in (paths.hf_cache, paths.tools):
        if not root.exists():
            continue
        for ext in ("*.gguf", "*.onnx"):
            for f in sorted(root.rglob(ext)):
                if f.is_file() and not f.is_symlink():
                    try:
                        found.append(f"{f.name} ({human_bytes(f.stat().st_size)})")
                    except OSError:
                        pass
    return found


def scan_temp_space(paths: StoragePaths) -> TempSpaceReport:
    """Scan all temporary-space folders and compare against /kaggle/working."""
    try:
        usage = shutil.disk_usage(paths.temp_root)
        disk_total, disk_used, disk_free = usage.total, usage.used, usage.free
    except OSError:
        disk_total = disk_used = disk_free = 0

    try:
        work_usage = shutil.disk_usage(paths.working_root)
        work_free = work_usage.free
    except OSError:
        work_free = 0
    work_used, _, _ = dir_stats(paths.working_root)

    category_specs = [
        ("Models & HF Cache", paths.hf_cache, "Weights, tokenizers, AWQ/GGUF/BnB snapshots"),
        ("Runtime Tools & TTS", paths.tools, "Kokoro ONNX, voices, llama.cpp, cloudflared"),
        ("Prompts & Generated Videos", paths.videos, "MP4 videos, thumbnails, prompts, storyboards, scene code"),
        ("Manim Scratch Media", paths.scratch, "Draft renders, partials, WAV audio, temp frames"),
        ("CPU Offload & Exports", paths.offload, "Model CPU offload buffers"),
        ("ZIP Bundles", paths.exports, "Download-all archive bundles"),
        ("Package Caches (uv/pip)", paths.uv_cache, "Wheel & uv installation cache"),
    ]

    categories: list[dict[str, Any]] = []
    videos_bytes = 0
    videos_count = 0

    for label, folder, purpose in category_specs:
        sz, fcount, items = dir_stats(folder)
        if folder == paths.videos and folder.exists():
            videos_bytes = sz
            videos_count = sum(1 for d in folder.iterdir() if d.is_dir())
        categories.append(
            {
                "label": label,
                "path": str(folder),
                "exists": folder.exists(),
                "file_count": fcount,
                "size_bytes": sz,
                "size_human": human_bytes(sz),
                "purpose": purpose,
                "top_items": items,
            }
        )

    return TempSpaceReport(
        temp_root=str(paths.temp_root),
        namespace_root=str(paths.namespace_root),
        is_kaggle_temp=paths.is_kaggle_temp,
        disk_total_bytes=disk_total,
        disk_used_bytes=disk_used,
        disk_free_bytes=disk_free,
        working_root=str(paths.working_root),
        working_used_bytes=work_used,
        working_free_bytes=work_free,
        categories=categories,
        models_detected=_detect_cached_models(paths),
        videos_count=videos_count,
        videos_total_bytes=videos_bytes,
        scanned_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )


def format_temp_space_markdown(report: TempSpaceReport) -> str:
    """Format TempSpaceReport as an easy-to-read Markdown report for the UI."""
    mode_badge = "Kaggle Temporary Storage (`/kaggle/temp`)" if report.is_kaggle_temp else f"Local/Fallback Temp Storage (`{report.temp_root}`)"
    lines = [
        f"### Storage Scanner — {mode_badge}",
        f"- **Scanned at:** `{report.scanned_at}`",
        f"- **Temp Root:** `{report.namespace_root}` — **Free:** `{human_bytes(report.disk_free_bytes)}` / `{human_bytes(report.disk_total_bytes)}`",
        f"- **Working Space (`{report.working_root}`):** Used `{human_bytes(report.working_used_bytes)}` (kept clean — heavy weights, prompts & videos live in temp space)",
        f"- **Stored Videos & Prompts:** `{report.videos_count}` job folders (`{human_bytes(report.videos_total_bytes)}`)",
        "",
        "| Category | Temp Path | Files | Size | Purpose |",
        "| :--- | :--- | ---: | ---: | :--- |",
    ]
    for cat in report.categories:
        lines.append(
            f"| {cat['label']} | `{cat['path']}` | {cat['file_count']} | {cat['size_human']} | {cat['purpose']} |"
        )

    lines.append("")
    if report.models_detected:
        lines.append("**Cached Models / Weights Found in Temp Space:**")
        for m in report.models_detected:
            lines.append(f"- `{m}`")
    else:
        lines.append("**Cached Models / Weights Found in Temp Space:** _None downloaded yet (or running in Mock-LLM mode)._")
    return "\n".join(lines)


def slugify(text: str, max_len: int = 42) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", text.strip().lower()).strip("-")
    return (cleaned[:max_len].strip("-")) or "explainer-video"


def create_job_dirs(paths: StoragePaths, prompt_or_title: str) -> tuple[str, Path, Path]:
    """Create timestamped output bundle dir in temp videos/ and a job scratch dir."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    slug = slugify(prompt_or_title)
    job_id = f"{stamp}_{slug}"
    output_dir = paths.videos / job_id
    counter = 1
    while output_dir.exists():
        job_id = f"{stamp}_{slug}_{counter}"
        output_dir = paths.videos / job_id
        counter += 1
    (output_dir / "scenes").mkdir(parents=True, exist_ok=True)
    (output_dir / "audio").mkdir(parents=True, exist_ok=True)

    scratch_dir = paths.scratch / job_id
    scratch_dir.mkdir(parents=True, exist_ok=True)
    return job_id, output_dir, scratch_dir


def cleanup_scratch(scratch_dir: Path) -> None:
    """Remove temporary Manim partials/frames after a job completes."""
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir, ignore_errors=True)


def list_video_bundles(paths: StoragePaths) -> list[dict[str, Any]]:
    """Return metadata for all generated explainer videos sorted newest first."""
    if not paths.videos.exists():
        return []
    bundles: list[dict[str, Any]] = []
    for entry in sorted(paths.videos.iterdir(), key=lambda p: p.name, reverse=True):
        if not entry.is_dir():
            continue
        manifest_path = entry / "manifest.json"
        video_path = entry / "final.mp4"
        thumb_path = entry / "thumbnail.jpg"
        prompt_path = entry / "prompt.txt"
        storyboard_path = entry / "storyboard.json"
        manifest: dict[str, Any] = {}
        if manifest_path.exists():
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                manifest = {}
        if not video_path.exists():
            continue
        sz, _, _ = dir_stats(entry)
        bundles.append(
            {
                "id": entry.name,
                "dir": str(entry),
                "title": manifest.get("title") or entry.name,
                "prompt": manifest.get("prompt") or (prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else ""),
                "created_at": manifest.get("created_at") or entry.name[:15],
                "duration_seconds": manifest.get("duration_seconds", 0.0),
                "quality": manifest.get("quality", ""),
                "style": manifest.get("style", ""),
                "video_path": str(video_path),
                "thumbnail_path": str(thumb_path) if thumb_path.exists() else None,
                "storyboard_path": str(storyboard_path) if storyboard_path.exists() else None,
                "manifest_path": str(manifest_path) if manifest_path.exists() else None,
                "size_bytes": sz,
                "size_human": human_bytes(sz),
            }
        )
    return bundles


def enforce_retention(paths: StoragePaths, max_videos: int = 20, max_storage_gb: float = 6.0) -> list[str]:
    """Delete oldest video bundles if count or disk size exceeds configured limits."""
    bundles = list_video_bundles(paths)  # newest first
    max_bytes = int(max_storage_gb * (1024**3))
    removed: list[str] = []

    # First enforce max_videos
    while len(bundles) > max_videos:
        oldest = bundles.pop()
        shutil.rmtree(oldest["dir"], ignore_errors=True)
        removed.append(oldest["id"])

    # Then enforce max_storage_gb
    total_bytes = sum(int(b["size_bytes"]) for b in bundles)
    while bundles and total_bytes > max_bytes:
        oldest = bundles.pop()
        total_bytes -= int(oldest["size_bytes"])
        shutil.rmtree(oldest["dir"], ignore_errors=True)
        removed.append(oldest["id"])

    return removed


def delete_video_bundle(paths: StoragePaths, video_id: str) -> bool:
    """Delete one video bundle safely (path-traversal protected)."""
    safe_name = Path(video_id).name
    if not safe_name or safe_name != video_id:
        return False
    target = paths.videos / safe_name
    if target.exists() and target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
        return True
    return False


def clear_all_videos(paths: StoragePaths) -> int:
    """Delete all generated video bundles from temp storage."""
    count = 0
    if paths.videos.exists():
        for entry in list(paths.videos.iterdir()):
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=True)
                count += 1
    return count


def create_library_zip(paths: StoragePaths) -> Path | None:
    """Zip all generated videos, prompts, storyboards, and scene code into exports/."""
    bundles = list_video_bundles(paths)
    if not bundles:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    zip_path = paths.exports / f"explainer_videos_{stamp}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for b in bundles:
            bdir = Path(b["dir"])
            for f in sorted(bdir.rglob("*")):
                if f.is_file() and not f.is_symlink():
                    arcname = Path(b["id"]) / f.relative_to(bdir)
                    zf.write(f, arcname=str(arcname))
    return zip_path
