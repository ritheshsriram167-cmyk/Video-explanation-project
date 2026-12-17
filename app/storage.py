"""Temporary-space scanner, output bundle storage, retention, and zip export."""

from __future__ import annotations

import json
import os
import re
import shutil
import zipfile
from dataclasses import dataclass, field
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
    downloaded_tools: list[str] = field(default_factory=list)
    zip_exports: list[dict[str, Any]] = field(default_factory=list)
    downloaded_videos_count: int = 0
    pending_videos_count: int = 0
    in_progress_videos_count: int = 0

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
            "downloaded_tools": self.downloaded_tools,
            "zip_exports": self.zip_exports,
            "videos_count": self.videos_count,
            "downloaded_videos_count": self.downloaded_videos_count,
            "pending_videos_count": self.pending_videos_count,
            "in_progress_videos_count": self.in_progress_videos_count,
            "videos_total_human": human_bytes(self.videos_total_bytes),
            "scanned_at": self.scanned_at,
        }


def _detect_cached_models(paths: StoragePaths) -> list[str]:
    """Scan HF cache and tools folder for downloaded weights and GGUF checkpoints."""
    found: list[str] = []
    hub_dir = paths.hf_cache / "hub"
    if hub_dir.exists():
        for entry in sorted(hub_dir.iterdir()):
            if entry.is_dir() and entry.name.startswith("models--"):
                sz, files, _ = dir_stats(entry)
                repo_name = entry.name[len("models--") :].replace("--", "/")
                found.append(f"{repo_name} ({human_bytes(sz)}, {files} files)")
    for root in (paths.hf_cache, paths.tools):
        if not root.exists():
            continue
        for f in sorted(root.rglob("*.gguf")):
            if f.is_file() and not f.is_symlink():
                try:
                    found.append(f"{f.name} ({human_bytes(f.stat().st_size)})")
                except OSError:
                    pass
    return found


def _detect_downloaded_tools(paths: StoragePaths) -> list[str]:
    """Scan tools directory for TTS models, llama.cpp binaries, cloudflared, and caches."""
    items: list[str] = []
    if not paths.tools.exists():
        return items

    for ext in ("*.onnx", "*.bin"):
        for f in sorted(paths.tools.rglob(ext)):
            if f.is_file() and not f.is_symlink():
                try:
                    rel = f.relative_to(paths.tools)
                    items.append(f"TTS / Model Asset: {rel} ({human_bytes(f.stat().st_size)})")
                except OSError:
                    pass

    for candidate in ("llama-server", "cloudflared"):
        for f in sorted(paths.tools.rglob(candidate)):
            if f.is_file() and not f.is_symlink():
                try:
                    rel = f.relative_to(paths.tools)
                    items.append(f"Runtime Binary: {rel} ({human_bytes(f.stat().st_size)})")
                except OSError:
                    pass

    for folder_name, label in (("torch", "Torch Cache"), ("cuda_cache", "CUDA JIT Cache"), ("llama.cpp", "llama.cpp Bundle")):
        folder = paths.tools / folder_name
        if folder.exists() and folder.is_dir():
            sz, fc, _ = dir_stats(folder)
            if fc > 0:
                items.append(f"{label}: {folder.name}/ ({human_bytes(sz)}, {fc} files)")
    return items


def list_exported_zips(paths: StoragePaths) -> list[dict[str, Any]]:
    """Scan exports/ directory for downloaded/exported library ZIP archives."""
    zips: list[dict[str, Any]] = []
    if not paths.exports.exists():
        return zips
    for f in sorted(paths.exports.glob("*.zip"), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True):
        if not f.is_file() or f.is_symlink():
            continue
        try:
            st = f.stat()
            created = datetime.fromtimestamp(st.st_mtime, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            zips.append(
                {
                    "name": f.name,
                    "path": str(f),
                    "size_bytes": st.st_size,
                    "size_human": human_bytes(st.st_size),
                    "created_at": created,
                }
            )
        except OSError:
            continue
    return zips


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

    bundles = list_video_bundles(paths)
    videos_count = len(bundles)
    downloaded_count = sum(1 for b in bundles if b.get("downloaded"))
    pending_count = len(bundles) - downloaded_count
    in_progress_count = 0
    if paths.videos.exists():
        for d in paths.videos.iterdir():
            if d.is_dir() and not (d / "final.mp4").exists():
                in_progress_count += 1

    zip_exports = list_exported_zips(paths)
    downloaded_tools = _detect_downloaded_tools(paths)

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
        downloaded_tools=downloaded_tools,
        zip_exports=zip_exports,
        videos_count=videos_count,
        downloaded_videos_count=downloaded_count,
        pending_videos_count=pending_count,
        in_progress_videos_count=in_progress_count,
        videos_total_bytes=videos_bytes,
        scanned_at=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
    )


def format_temp_space_markdown(report: TempSpaceReport) -> str:
    """Format TempSpaceReport as an easy-to-read Markdown report for the UI."""
    mode_badge = "Kaggle Temporary Storage (`/kaggle/temp`)" if report.is_kaggle_temp else f"Local/Fallback Temp Storage (`{report.temp_root}`)"
    lines = [
        f"### Storage & Downloads Scanner — {mode_badge}",
        f"- **Scanned at:** `{report.scanned_at}`",
        f"- **Temp Root:** `{report.namespace_root}` — **Free:** `{human_bytes(report.disk_free_bytes)}` / `{human_bytes(report.disk_total_bytes)}`",
        f"- **Working Space (`{report.working_root}`):** Used `{human_bytes(report.working_used_bytes)}` (kept clean — heavy weights, prompts & videos live in temp space)",
        (
            f"- **Videos Summary:** `{report.videos_count}` Generated "
            f"(`{report.downloaded_videos_count}` Downloaded · `{report.pending_videos_count}` Pending Download"
            + (f" · `{report.in_progress_videos_count}` In-Progress/Partial" if report.in_progress_videos_count else "")
            + f", `{human_bytes(report.videos_total_bytes)}`)"
        ),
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
        lines.append("**Downloaded Hugging Face / GGUF Models in Temp Space:**")
        for m in report.models_detected:
            lines.append(f"- `{m}`")
    else:
        lines.append("**Downloaded Hugging Face / GGUF Models in Temp Space:** _None downloaded yet (or running in Mock-LLM mode)._")

    lines.append("")
    if report.downloaded_tools:
        lines.append("**Downloaded TTS Voices & Runtime Tools:**")
        for t in report.downloaded_tools:
            lines.append(f"- `{t}`")
    else:
        lines.append("**Downloaded TTS Voices & Runtime Tools:** _None downloaded yet._")

    lines.append("")
    if report.zip_exports:
        lines.append("**Exported Library ZIP Downloads:**")
        for z in report.zip_exports:
            lines.append(f"- `{z['name']}` ({z['size_human']}, exported {z['created_at']})")
    else:
        lines.append("**Exported Library ZIP Downloads:** _No ZIP archives exported yet._")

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
    (output_dir / "audio_raw").mkdir(parents=True, exist_ok=True)
    (output_dir / "renders").mkdir(parents=True, exist_ok=True)

    scratch_dir = paths.scratch / job_id
    scratch_dir.mkdir(parents=True, exist_ok=True)
    return job_id, output_dir, scratch_dir


def cleanup_scratch(scratch_dir: Path) -> None:
    """Remove temporary Manim partials/frames after a job completes."""
    if scratch_dir.exists():
        shutil.rmtree(scratch_dir, ignore_errors=True)


def _download_meta_path(bundle_dir: Path) -> Path:
    return bundle_dir / "download_meta.json"


def _read_download_meta(bundle_dir: Path) -> dict[str, Any]:
    meta_path = _download_meta_path(bundle_dir)
    if not meta_path.exists():
        return {}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def resolve_video_bundle_id(paths: StoragePaths, video_id_or_path: str | None) -> str:
    """Resolve either a bundle ID or a final.mp4 path under paths.videos to a safe bundle ID."""
    if not video_id_or_path:
        return ""
    raw = str(video_id_or_path).strip()
    cand = Path(raw)
    if cand.name == "final.mp4" and cand.parent.parent == paths.videos:
        safe = cand.parent.name
    elif "/" in raw or "\\" in raw:
        try:
            rel = cand.resolve().relative_to(paths.videos.resolve())
            safe = rel.parts[0] if rel.parts else ""
        except Exception:
            safe = ""
    else:
        safe = Path(raw).name
    if not safe or safe in {".", ".."}:
        return ""
    target = paths.videos / safe
    return safe if (target.exists() and target.is_dir()) else ""


def record_video_download(
    paths: StoragePaths,
    video_id_or_path: str | None,
    *,
    via: str = "direct_mp4",
    zip_file: str = "",
) -> bool:
    """Persist download count and timestamp on disk for a generated video bundle."""
    bundle_id = resolve_video_bundle_id(paths, video_id_or_path)
    if not bundle_id:
        return False
    bdir = paths.videos / bundle_id
    existing = _read_download_meta(bdir)
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    payload = {
        "downloaded": True,
        "download_count": int(existing.get("download_count", 0)) + 1,
        "last_downloaded_at": now_str,
        "last_via": via,
        "zip_file": zip_file or str(existing.get("zip_file", "")),
    }
    meta_path = _download_meta_path(bdir)
    tmp_path = meta_path.with_name(f".{meta_path.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        os.replace(tmp_path, meta_path)
        return True
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        return False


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
        dl_meta = _read_download_meta(entry)
        scenes_dir = entry / "scenes"
        scenes_count = len(list(scenes_dir.glob("*.py"))) if scenes_dir.exists() else 0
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
                "scenes_count": scenes_count,
                "generated": True,
                "downloaded": bool(dl_meta.get("downloaded", False)),
                "download_count": int(dl_meta.get("download_count", 0)),
                "last_downloaded_at": str(dl_meta.get("last_downloaded_at", "")),
                "last_via": str(dl_meta.get("last_via", "")),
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
    """Zip all generated videos, prompts, storyboards, and scene code into exports/ and record downloads."""
    bundles = list_video_bundles(paths)
    if not bundles:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    zip_path = paths.exports / f"explainer_videos_{stamp}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for b in bundles:
            bdir = Path(b["dir"])
            for f in sorted(bdir.rglob("*")):
                if f.is_file() and not f.is_symlink() and f.name != "download_meta.json":
                    arcname = Path(b["id"]) / f.relative_to(bdir)
                    zf.write(f, arcname=str(arcname))
    for b in bundles:
        record_video_download(paths, b["id"], via="zip_export", zip_file=zip_path.name)
    return zip_path


def _job_state_path(paths: StoragePaths) -> Path:
    return paths.namespace_root / "state" / "latest_job.json"


def save_active_job_state(paths: StoragePaths, state: dict[str, Any]) -> None:
    """Persist the latest job progress snapshot atomically inside temp storage."""
    target = _job_state_path(paths)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, target)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def load_active_job_state(paths: StoragePaths) -> dict[str, Any] | None:
    """Load the persisted job snapshot from temp storage if available and valid."""
    target = _job_state_path(paths)
    if not target.exists():
        return None
    try:
        data = json.loads(target.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _atomic_write_json(target: Path, data: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp_path, target)
    except OSError:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass


def save_project_checkpoint(output_dir: Path, checkpoint: dict[str, Any]) -> None:
    """Save resumable per-project checkpoint state atomically inside output_dir."""
    _atomic_write_json(output_dir / "checkpoint.json", checkpoint)


def load_project_checkpoint(output_dir: Path) -> dict[str, Any] | None:
    """Load resumable per-project checkpoint state from output_dir if present."""
    ckpt = output_dir / "checkpoint.json"
    if not ckpt.exists():
        return None
    try:
        data = json.loads(ckpt.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_scene_files(scenes_dir: Path) -> dict[int, str]:
    codes: dict[int, str] = {}
    if not scenes_dir.exists():
        return codes
    for py in sorted(scenes_dir.glob("*.py")):
        m = re.search(r"(\d+)", py.stem)
        if not m:
            continue
        try:
            codes[int(m.group(1))] = py.read_text(encoding="utf-8")
        except OSError:
            continue
    return codes


def _read_rendered_scene_indices(renders_dir: Path) -> list[int]:
    if not renders_dir.exists():
        return []
    out: list[int] = []
    for mp4 in sorted(renders_dir.glob("*.mp4")):
        if mp4.is_file() and mp4.stat().st_size > 0:
            m = re.search(r"(\d+)", mp4.stem)
            if m:
                out.append(int(m.group(1)))
    return sorted(set(out))


def list_unfinished_projects(paths: StoragePaths, active_job_id: str = "") -> list[dict[str, Any]]:
    """Scan paths.videos for incomplete, stopped, interrupted, or errored resumable projects."""
    if not paths.videos.exists():
        return []
    pending: list[dict[str, Any]] = []
    for entry in sorted(paths.videos.iterdir(), key=lambda p: p.name, reverse=True):
        if not entry.is_dir():
            continue
        if (entry / "final.mp4").exists():
            continue
        ckpt = load_project_checkpoint(entry) or {}
        prompt_path = entry / "prompt.txt"
        sb_path = entry / "storyboard.json"
        log_path = entry / "log.txt"

        prompt = str(ckpt.get("prompt") or "")
        if not prompt and prompt_path.exists():
            try:
                prompt = prompt_path.read_text(encoding="utf-8").strip()
            except OSError:
                prompt = ""

        sb_data: dict[str, Any] = {}
        title = ""
        total_scenes = 0
        if sb_path.exists():
            try:
                sb_data = json.loads(sb_path.read_text(encoding="utf-8"))
                title = str(sb_data.get("title") or "")
                total_scenes = len(sb_data.get("scenes") or [])
            except (OSError, json.JSONDecodeError):
                sb_data = {}

        scene_codes = _read_scene_files(entry / "scenes")
        rendered_indices = _read_rendered_scene_indices(entry / "renders")
        raw_status = str(ckpt.get("status") or "incomplete")
        if entry.name == active_job_id and active_job_id:
            status = "running"
        elif raw_status == "running":
            status = "interrupted"
        else:
            status = raw_status

        steps = ckpt.get("completed_steps") or {}
        verified_scenes = sorted(
            {int(x) for x in (steps.get("verified_scenes") or list(scene_codes.keys())) if str(x).isdigit()}
        )
        sz, _, _ = dir_stats(entry)
        pending.append(
            {
                "id": entry.name,
                "dir": str(entry),
                "title": title or (prompt[:48] + ("..." if len(prompt) > 48 else "")) or entry.name,
                "prompt": prompt,
                "status": status,
                "stage": str(ckpt.get("stage") or ("Writing" if sb_path.exists() else "Planning")),
                "progress": float(ckpt.get("progress", 0.0)),
                "message": str(ckpt.get("message") or ""),
                "error": str(ckpt.get("error") or ""),
                "has_storyboard": sb_path.exists() and total_scenes > 0,
                "total_scenes": total_scenes,
                "verified_scenes": verified_scenes,
                "rendered_scenes": rendered_indices,
                "scenes_count": len(scene_codes),
                "request": dict(ckpt.get("request") or {}),
                "updated_at": str(ckpt.get("updated_at") or entry.name[:15]),
                "size_bytes": sz,
                "size_human": human_bytes(sz),
                "has_log": log_path.exists(),
                "can_resume": bool(prompt or sb_path.exists()),
            }
        )
    return pending


def load_project_bundle(paths: StoragePaths, project_id: str | None) -> dict[str, Any] | None:
    """Load complete details for any completed OR unfinished project under paths.videos."""
    if not project_id:
        return None
    safe_name = Path(str(project_id)).name
    if not safe_name or safe_name != str(project_id):
        return None
    entry = paths.videos / safe_name
    if not entry.exists() or not entry.is_dir():
        return None

    ckpt = load_project_checkpoint(entry) or {}
    manifest_path = entry / "manifest.json"
    manifest: dict[str, Any] = {}
    if manifest_path.exists():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            manifest = {}

    prompt_path = entry / "prompt.txt"
    prompt = str(ckpt.get("prompt") or manifest.get("prompt") or "")
    if not prompt and prompt_path.exists():
        try:
            prompt = prompt_path.read_text(encoding="utf-8").strip()
        except OSError:
            prompt = ""

    sb_path = entry / "storyboard.json"
    sb_text = "{}"
    title = str(manifest.get("title") or "")
    if sb_path.exists():
        try:
            sb_text = sb_path.read_text(encoding="utf-8")
            if not title:
                parsed = json.loads(sb_text)
                title = str(parsed.get("title") or "")
        except (OSError, json.JSONDecodeError):
            pass

    scene_codes = _read_scene_files(entry / "scenes")
    code_text = "\n\n".join(f"# === Scene {k} ===\n{v}" for k, v in sorted(scene_codes.items()))
    if not code_text:
        code_text = "# No scene files recorded yet."

    log_path = entry / "log.txt"
    log_text = ""
    if log_path.exists():
        try:
            log_text = "\n".join(log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-160:])
        except OSError:
            log_text = ""

    video_path = entry / "final.mp4"
    dl_meta = _read_download_meta(entry)
    request_cfg = dict(ckpt.get("request") or {})
    if not request_cfg and manifest:
        request_cfg = {
            "quality": manifest.get("quality", "720p30"),
            "style": manifest.get("style", "Midnight"),
            "audience_level": manifest.get("audience_level", "intermediate"),
        }

    sz, _, _ = dir_stats(entry)
    return {
        "id": entry.name,
        "dir": str(entry),
        "title": title or entry.name,
        "prompt": prompt,
        "completed": video_path.exists(),
        "video_path": str(video_path) if video_path.exists() else None,
        "storyboard_json": sb_text,
        "scene_codes": scene_codes,
        "code_text": code_text,
        "log_text": log_text,
        "request": request_cfg,
        "checkpoint": ckpt,
        "manifest": manifest,
        "downloaded": bool(dl_meta.get("downloaded", False)),
        "download_count": int(dl_meta.get("download_count", 0)),
        "last_downloaded_at": str(dl_meta.get("last_downloaded_at", "")),
        "size_bytes": sz,
        "size_human": human_bytes(sz),
    }


def scan_runtime_resources(
    paths: StoragePaths,
    llm_port: int = 8000,
    mock_llm: bool = False,
    active_job_id: str = "",
) -> dict[str, Any]:
    """Scan installed system tools, Python libs, downloaded models/TTS, live LLM port, and projects."""
    import importlib.util
    import urllib.error
    import urllib.request

    tools = {
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "ffprobe": bool(shutil.which("ffprobe")),
        "dvisvgm": bool(shutil.which("dvisvgm")),
        "latex": bool(shutil.which("latex") or shutil.which("pdflatex")),
        "cloudflared": bool(shutil.which("cloudflared") or (paths.tools / "cloudflared").exists()),
        "llama_server": bool(shutil.which("llama-server") or any((paths.tools / "llama.cpp").rglob("llama-server")) if (paths.tools / "llama.cpp").exists() else bool(shutil.which("llama-server"))),
    }
    packages = {
        "manim": importlib.util.find_spec("manim") is not None,
        "gradio": importlib.util.find_spec("gradio") is not None,
        "vllm": importlib.util.find_spec("vllm") is not None,
        "transformers": importlib.util.find_spec("transformers") is not None,
        "kokoro_onnx": importlib.util.find_spec("kokoro_onnx") is not None,
    }

    llm_running = False
    llm_models: list[str] = []
    if not mock_llm:
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{llm_port}/v1/models", method="GET")
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(req, timeout=1.5) as resp:
                if resp.status == 200:
                    payload = json.loads(resp.read().decode("utf-8", errors="ignore"))
                    llm_models = [str(m.get("id", "")) for m in (payload.get("data") or []) if m.get("id")]
                    llm_running = True
        except Exception:
            llm_running = False

    report = scan_temp_space(paths)
    completed = list_video_bundles(paths)
    unfinished = list_unfinished_projects(paths, active_job_id=active_job_id)

    return {
        "scanned_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "temp_root": str(paths.namespace_root),
        "disk_free_human": human_bytes(report.disk_free_bytes),
        "tools": tools,
        "packages": packages,
        "selftest_cached": (paths.namespace_root / ".selftest_ok").exists(),
        "sys_deps_cached": (paths.namespace_root / ".sys_deps_ok").exists(),
        "models_detected": report.models_detected,
        "downloaded_tools": report.downloaded_tools,
        "zip_exports": report.zip_exports,
        "llm_running": llm_running,
        "llm_models": llm_models,
        "completed_count": len(completed),
        "downloaded_videos_count": report.downloaded_videos_count,
        "unfinished_count": len(unfinished),
        "unfinished_projects": unfinished,
    }


def format_resource_scan_markdown(res: dict[str, Any]) -> str:
    """Format scan_runtime_resources dict cleanly for logs and UI display."""
    tool_str = ", ".join(f"{k}: {'OK' if v else 'MISSING'}" for k, v in res.get("tools", {}).items())
    pkg_str = ", ".join(f"{k}: {'OK' if v else 'NO'}" for k, v in res.get("packages", {}).items())
    llm_str = (
        f"RUNNING ({', '.join(res.get('llm_models') or ['active'])})"
        if res.get("llm_running")
        else "Stopped / Not Started Yet"
    )
    lines = [
        f"### Environment & Resume Resource Scan (`{res.get('scanned_at', '')}`)",
        f"- **System Tools:** `{tool_str}`",
        f"- **Python Packages:** `{pkg_str}`",
        f"- **Cached Checks:** `sys_deps={res.get('sys_deps_cached')}` · `selftest={res.get('selftest_cached')}` · Temp Free: `{res.get('disk_free_human', '0 B')}`",
        f"- **Model Server:** `{llm_str}`",
        f"- **Cached Models:** `{len(res.get('models_detected', []))}` · **TTS/Tools:** `{len(res.get('downloaded_tools', []))}` · **ZIP Exports:** `{len(res.get('zip_exports', []))}`",
        f"- **Projects in Temp Space:** `{res.get('completed_count', 0)}` Completed (`{res.get('downloaded_videos_count', 0)}` Downloaded) · `{res.get('unfinished_count', 0)}` Unfinished / Resumable",
    ]
    return "\n".join(lines)
