"""Stage 4 & Stage 8: Sandboxed subprocess Manim renderer with parallel CPU execution."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.pipeline.events import check_cancelled
from app.pipeline.lint import build_lint_wrapped_source, read_lint_warnings
from app.safety import make_preexec_limits

QUALITY_FLAG_MAP = {
    "480p15": "-ql",
    "draft": "-ql",
    "720p30": "-qm",
    "1080p30": "-qh",
}


@dataclass
class RenderResult:
    ok: bool
    scene_index: int
    video_path: Path | None = None
    duration_seconds: float = 0.0
    stderr_tail: str = ""
    lint_warnings: list[str] = field(default_factory=list)


def probe_media_duration(media_path: Path) -> float:
    """Measure exact duration in seconds using ffprobe."""
    if not media_path.exists():
        return 0.0
    try:
        res = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(media_path),
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        return max(0.0, float(res.stdout.strip()))
    except Exception:
        return 0.0


def _locate_rendered_mp4(media_dir: Path, target_class: str) -> Path | None:
    if not media_dir.exists():
        return None
    matches = sorted(
        media_dir.rglob(f"{target_class}.mp4"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if matches:
        return matches[0]
    any_mp4 = sorted(
        (p for p in media_dir.rglob("*.mp4") if "partial_movie_files" not in p.parts),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    return any_mp4[0] if any_mp4 else None


def render_scene_subprocess(
    scene_index: int,
    scene_code: str,
    scratch_dir: Path,
    *,
    quality: str = "480p15",
    timeout_seconds: int = 120,
    inject_lint: bool = True,
    cancel_event: threading.Event | None = None,
) -> RenderResult:
    """Execute Manim CE in an isolated subprocess inside scratch_dir."""
    check_cancelled(cancel_event)

    work_dir = scratch_dir / f"render_scene_{scene_index}_{quality}"
    media_dir = work_dir / "media"
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    base_class = f"Scene{scene_index}"
    lint_out = work_dir / "lint_warnings.json"
    if inject_lint:
        src_text, target_class = build_lint_wrapped_source(scene_code, base_class, lint_out)
    else:
        src_text, target_class = scene_code, base_class

    script_path = work_dir / f"scene_{scene_index}.py"
    script_path.write_text(src_text, encoding="utf-8")

    q_flag = QUALITY_FLAG_MAP.get(quality, "-ql")
    cmd = [
        sys.executable,
        "-m",
        "manim",
        "render",
        q_flag,
        "--disable_caching",
        "--media_dir",
        str(media_dir),
        str(script_path),
        target_class,
    ]

    env = os.environ.copy()
    env["TMPDIR"] = str(work_dir)
    env["TEMP"] = str(work_dir)
    env["TMP"] = str(work_dir)
    # Keep Manim rendering strictly on CPU so GPUs belong exclusively to the LLM
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["OPENBLAS_NUM_THREADS"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    preexec = make_preexec_limits(memory_limit_mb=6144, cpu_seconds=timeout_seconds)
    proc = subprocess.Popen(
        cmd,
        cwd=str(work_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
        preexec_fn=preexec,
    )

    # Poll with cancellation awareness
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []
    deadline_step = 0.4
    elapsed = 0.0
    while proc.poll() is None:
        if cancel_event is not None and cancel_event.is_set():
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            check_cancelled(cancel_event)
        try:
            out, err = proc.communicate(timeout=deadline_step)
            if out:
                stdout_chunks.append(out)
            if err:
                stderr_chunks.append(err)
            break
        except subprocess.TimeoutExpired:
            elapsed += deadline_step
            if elapsed >= timeout_seconds:
                proc.kill()
                out, err = proc.communicate()
                if err:
                    stderr_chunks.append(err)
                return RenderResult(
                    ok=False,
                    scene_index=scene_index,
                    stderr_tail=f"TimeoutError: Manim render exceeded {timeout_seconds}s.\n"
                    + "\n".join("".join(stderr_chunks).splitlines()[-30:]),
                )

    if not stdout_chunks and not stderr_chunks:
        out, err = proc.communicate()
        stdout_chunks.append(out or "")
        stderr_chunks.append(err or "")

    full_err = "".join(stderr_chunks) + "\n" + "".join(stdout_chunks)
    err_lines = full_err.strip().splitlines()
    err_tail = "\n".join(err_lines[-40:])

    if proc.returncode != 0:
        return RenderResult(ok=False, scene_index=scene_index, stderr_tail=err_tail)

    mp4 = _locate_rendered_mp4(media_dir, target_class)
    if mp4 is None or not mp4.exists():
        return RenderResult(
            ok=False,
            scene_index=scene_index,
            stderr_tail=f"Manim exited 0 but no MP4 was produced.\n{err_tail}",
        )

    warnings = read_lint_warnings(lint_out) if inject_lint else []
    duration = probe_media_duration(mp4)
    return RenderResult(
        ok=True,
        scene_index=scene_index,
        video_path=mp4,
        duration_seconds=duration,
        stderr_tail=err_tail,
        lint_warnings=warnings,
    )


def render_scenes_parallel(
    scene_codes: dict[int, str],
    scratch_dir: Path,
    *,
    quality: str = "720p30",
    timeout_seconds: int = 240,
    max_workers: int = 4,
    inject_lint: bool = False,
    cancel_event: threading.Event | None = None,
) -> dict[int, RenderResult]:
    """Render multiple scenes concurrently across CPU cores."""
    workers = max(1, min(max_workers, os.cpu_count() or 2, len(scene_codes)))
    results: dict[int, RenderResult] = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        future_map: dict[Any, int] = {
            pool.submit(
                render_scene_subprocess,
                idx,
                code,
                scratch_dir,
                quality=quality,
                timeout_seconds=timeout_seconds,
                inject_lint=inject_lint,
                cancel_event=cancel_event,
            ): idx
            for idx, code in scene_codes.items()
        }
        for fut in as_completed(future_map):
            idx = future_map[fut]
            results[idx] = fut.result()
    return results
