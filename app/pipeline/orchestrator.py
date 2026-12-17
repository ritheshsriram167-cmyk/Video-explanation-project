"""Pipeline job queue, persistent state checkpoints, resume/edit support, and 10-stage orchestrator."""

from __future__ import annotations

import logging
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from app.config import AppConfig
from app.llm.manager import LLMManager
from app.pipeline.assemble import assemble_final_video
from app.pipeline.events import CancellationError, EventEmitter, PipelineEvent, check_cancelled
from app.pipeline.fixer import build_and_verify_scene
from app.pipeline.narrate import (
    NarratorEngine,
    adjust_scene_waits_for_audio,
    measure_wav_duration,
    time_stretch_audio_to_match,
)
from app.pipeline.planner import Storyboard, plan_storyboard
from app.pipeline.render import RenderResult, probe_media_duration, render_scenes_parallel
from app.safety import check_manim_code
from app.storage import (
    cleanup_scratch,
    create_job_dirs,
    enforce_retention,
    load_active_job_state,
    load_project_bundle,
    load_project_checkpoint,
    save_active_job_state,
    save_project_checkpoint,
)

logger = logging.getLogger("explainer.pipeline.orchestrator")


def _utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


@dataclass
class JobRequest:
    prompt: str
    target_length_seconds: int = 60
    quality: str = "720p30"
    narration_enabled: bool = True
    voice: str = "af_heart"
    burn_subtitles: bool = True
    audience_level: str = "intermediate"
    style: str = "Midnight"
    max_fix_attempts: int = 4
    resume_job_id: str = ""
    edited_storyboard_json: str = ""
    edited_scene_codes: dict[int, str] = field(default_factory=dict)
    force_from_stage: str = ""


@dataclass
class JobOutcome:
    ok: bool
    job_id: str
    output_dir: Path | None = None
    final_video_path: Path | None = None
    storyboard: Storyboard | None = None
    scene_codes: dict[int, str] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)
    error: str = ""
    cancelled: bool = False


@dataclass
class JobSnapshot:
    """Thread-safe, disk-backed view of the active or most recent explainer job."""

    seq: int = 0
    job_id: str = ""
    status: str = "idle"  # "idle" | "running" | "done" | "error" | "cancelled" | "interrupted"
    stage: str = "Planning"
    progress: float = 0.0
    message: str = "Idle — ready to generate."
    prompt: str = ""
    request: dict[str, Any] = field(default_factory=dict)
    output_dir: str = ""
    final_video_path: str = ""
    storyboard_json: str = "{}"
    scene_codes: dict[int, str] = field(default_factory=dict)
    manifest: dict[str, Any] = field(default_factory=dict)
    log_lines: list[str] = field(default_factory=list)
    token_tail: str = ""
    error: str = ""
    started_at: str = ""
    updated_at: str = ""
    sb_seq: int = 0
    code_seq: int = 0
    video_seq: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "seq": self.seq,
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "progress": self.progress,
            "message": self.message,
            "prompt": self.prompt,
            "request": dict(self.request),
            "output_dir": self.output_dir,
            "final_video_path": self.final_video_path,
            "storyboard_json": self.storyboard_json,
            "scene_codes": {str(k): v for k, v in sorted(self.scene_codes.items())},
            "manifest": dict(self.manifest),
            "log_lines": list(self.log_lines),
            "token_tail": self.token_tail,
            "error": self.error,
            "started_at": self.started_at,
            "updated_at": self.updated_at,
            "sb_seq": self.sb_seq,
            "code_seq": self.code_seq,
            "video_seq": self.video_seq,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> JobSnapshot:
        raw_codes = data.get("scene_codes") or {}
        codes: dict[int, str] = {}
        if isinstance(raw_codes, dict):
            for k, v in raw_codes.items():
                try:
                    codes[int(k)] = str(v)
                except (TypeError, ValueError):
                    pass
        return cls(
            seq=int(data.get("seq", 0)),
            job_id=str(data.get("job_id", "")),
            status=str(data.get("status", "idle")),
            stage=str(data.get("stage", "Planning")),
            progress=float(data.get("progress", 0.0)),
            message=str(data.get("message", "Idle — ready to generate.")),
            prompt=str(data.get("prompt", "")),
            request=dict(data.get("request") or {}),
            output_dir=str(data.get("output_dir", "")),
            final_video_path=str(data.get("final_video_path", "")),
            storyboard_json=str(data.get("storyboard_json") or "{}"),
            scene_codes=codes,
            manifest=dict(data.get("manifest") or {}),
            log_lines=[str(x) for x in (data.get("log_lines") or [])[-250:]],
            token_tail=str(data.get("token_tail", ""))[-3500:],
            error=str(data.get("error", "")),
            started_at=str(data.get("started_at", "")),
            updated_at=str(data.get("updated_at", "")),
            sb_seq=int(data.get("sb_seq", 0)),
            code_seq=int(data.get("code_seq", 0)),
            video_seq=int(data.get("video_seq", 0)),
        )


class ExplainerOrchestrator:
    """Runs one explainer video generation job at a time with checkpoints, resume, edits & Stop support."""

    def __init__(self, config: AppConfig, llm_manager: LLMManager) -> None:
        self.config = config
        self.llm_manager = llm_manager
        self.narrator = NarratorEngine(config)
        self._lock = threading.RLock()
        self._cancel_event = threading.Event()
        self._running = False
        self._worker_thread: threading.Thread | None = None
        self._last_disk_flush = 0.0
        self._snapshot = self._restore_initial_snapshot()

    def _restore_initial_snapshot(self) -> JobSnapshot:
        raw = load_active_job_state(self.config.paths)
        if not raw:
            return JobSnapshot()
        snap = JobSnapshot.from_dict(raw)
        if snap.final_video_path and not Path(snap.final_video_path).exists():
            snap.final_video_path = ""
        if snap.status == "running":
            snap.status = "interrupted"
            snap.stage = "Done"
            snap.error = "Previous generation was paused/interrupted — click Continue Pending Project to resume."
            snap.message = snap.error
            snap.token_tail = ""
            snap.log_lines.append(f"[{_utc_iso()}] [Done] {snap.error}")
            snap.seq += 1
            snap.updated_at = _utc_iso()
            save_active_job_state(self.config.paths, snap.to_dict())
            if snap.output_dir:
                out_dir = Path(snap.output_dir)
                if out_dir.exists():
                    ckpt = load_project_checkpoint(out_dir) or {}
                    ckpt["status"] = "interrupted"
                    ckpt["error"] = snap.error
                    ckpt["updated_at"] = snap.updated_at
                    save_project_checkpoint(out_dir, ckpt)
        return snap

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def get_snapshot(self) -> JobSnapshot:
        with self._lock:
            return JobSnapshot(
                seq=self._snapshot.seq,
                job_id=self._snapshot.job_id,
                status=self._snapshot.status,
                stage=self._snapshot.stage,
                progress=self._snapshot.progress,
                message=self._snapshot.message,
                prompt=self._snapshot.prompt,
                request=dict(self._snapshot.request),
                output_dir=self._snapshot.output_dir,
                final_video_path=self._snapshot.final_video_path,
                storyboard_json=self._snapshot.storyboard_json,
                scene_codes=dict(self._snapshot.scene_codes),
                manifest=dict(self._snapshot.manifest),
                log_lines=list(self._snapshot.log_lines),
                token_tail=self._snapshot.token_tail,
                error=self._snapshot.error,
                started_at=self._snapshot.started_at,
                updated_at=self._snapshot.updated_at,
                sb_seq=self._snapshot.sb_seq,
                code_seq=self._snapshot.code_seq,
                video_seq=self._snapshot.video_seq,
            )

    def clear_deleted_video(self, video_id: str | None = None) -> None:
        with self._lock:
            if not self._snapshot.final_video_path and video_id != self._snapshot.job_id:
                return
            if video_id is None or self._snapshot.job_id == video_id:
                self._snapshot.final_video_path = ""
                if video_id is None or self._snapshot.job_id == video_id:
                    if not (self._snapshot.output_dir and Path(self._snapshot.output_dir).exists()):
                        self._snapshot.status = "idle"
                        self._snapshot.message = "Idle — ready to generate."
                self._snapshot.video_seq += 1
                self._snapshot.seq += 1
                self._snapshot.updated_at = _utc_iso()
                save_active_job_state(self.config.paths, self._snapshot.to_dict())

    def cancel_current(self) -> None:
        self._cancel_event.set()
        with self._lock:
            if self._running:
                self._snapshot.message = "Stopping cleanly — saving progress so you can resume anytime..."
                self._snapshot.seq += 1
                self._snapshot.updated_at = _utc_iso()
                save_active_job_state(self.config.paths, self._snapshot.to_dict())

    def _flush_snapshot_locked(self, force: bool = False) -> None:
        now = time.monotonic()
        if force or (now - self._last_disk_flush) >= 2.0:
            self._last_disk_flush = now
            save_active_job_state(self.config.paths, self._snapshot.to_dict())

    def _update_snapshot_from_event(self, ev: PipelineEvent) -> None:
        with self._lock:
            if self._snapshot.job_id and ev.job_id and ev.job_id != self._snapshot.job_id:
                return
            prev_stage = self._snapshot.stage
            self._snapshot.stage = ev.stage
            self._snapshot.progress = ev.progress
            if ev.message:
                self._snapshot.message = ev.message
                self._snapshot.log_lines.append(f"[{ev.timestamp}] [{ev.stage}] {ev.message}")
                if len(self._snapshot.log_lines) > 250:
                    del self._snapshot.log_lines[: len(self._snapshot.log_lines) - 250]
            if ev.token_chunk:
                self._snapshot.token_tail = (self._snapshot.token_tail + ev.token_chunk)[-3500:]
            self._snapshot.seq += 1
            self._snapshot.updated_at = _utc_iso()
            self._flush_snapshot_locked(force=bool(ev.message) or (ev.stage != prev_stage))

    def _record_storyboard(self, job_id: str, storyboard: Storyboard) -> None:
        sb_json = storyboard.model_dump_json(indent=2)
        with self._lock:
            if self._snapshot.job_id != job_id:
                return
            self._snapshot.storyboard_json = sb_json
            self._snapshot.sb_seq += 1
            self._snapshot.seq += 1
            self._snapshot.updated_at = _utc_iso()
            self._flush_snapshot_locked(force=True)

    def _record_scene_code(self, job_id: str, scene_index: int, code: str) -> None:
        with self._lock:
            if self._snapshot.job_id != job_id:
                return
            self._snapshot.scene_codes[scene_index] = code
            self._snapshot.code_seq += 1
            self._snapshot.seq += 1
            self._snapshot.updated_at = _utc_iso()
            self._flush_snapshot_locked(force=True)

    def _prepare_job_dirs_and_snapshot(self, req: JobRequest) -> tuple[str, Path, Path]:
        resuming_id = Path(req.resume_job_id).name if req.resume_job_id else ""
        resumed_bundle = load_project_bundle(self.config.paths, resuming_id) if resuming_id else None

        if resumed_bundle is not None:
            job_id = resumed_bundle["id"]
            output_dir = Path(resumed_bundle["dir"])
            for sub in ("scenes", "audio", "audio_raw", "renders"):
                (output_dir / sub).mkdir(parents=True, exist_ok=True)
            scratch_dir = self.config.paths.scratch / job_id
            scratch_dir.mkdir(parents=True, exist_ok=True)
            init_sb = resumed_bundle.get("storyboard_json") or "{}"
            init_codes = dict(resumed_bundle.get("scene_codes") or {})
            prior_logs = [ln for ln in (resumed_bundle.get("log_text") or "").splitlines() if ln][-120:]
            start_msg = f"Resuming project '{job_id}' from saved checkpoint..."
        else:
            job_id, output_dir, scratch_dir = create_job_dirs(self.config.paths, req.prompt)
            init_sb = "{}"
            init_codes = {}
            prior_logs = []
            start_msg = f"Starting job '{job_id}' inside temp space..."

        now_str = _utc_iso()
        prev_sb_seq = self._snapshot.sb_seq
        prev_code_seq = self._snapshot.code_seq
        prev_video_seq = self._snapshot.video_seq
        prev_seq = self._snapshot.seq
        req_dict = {
            "prompt": req.prompt,
            "target_length_seconds": req.target_length_seconds,
            "quality": req.quality,
            "narration_enabled": req.narration_enabled,
            "voice": req.voice,
            "burn_subtitles": req.burn_subtitles,
            "audience_level": req.audience_level,
            "style": req.style,
            "max_fix_attempts": req.max_fix_attempts,
        }
        prior_logs.append(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] [Planning] {start_msg}")
        self._snapshot = JobSnapshot(
            seq=prev_seq + 1,
            job_id=job_id,
            status="running",
            stage="Planning",
            progress=0.01,
            message=start_msg,
            prompt=req.prompt,
            request=req_dict,
            output_dir=str(output_dir),
            final_video_path="",
            storyboard_json=init_sb,
            scene_codes=init_codes,
            manifest={},
            log_lines=prior_logs[-250:],
            token_tail="",
            error="",
            started_at=now_str,
            updated_at=now_str,
            sb_seq=prev_sb_seq + 1,
            code_seq=prev_code_seq + 1,
            video_seq=prev_video_seq,
        )
        self._flush_snapshot_locked(force=True)
        return job_id, output_dir, scratch_dir

    def submit_job(
        self,
        req: JobRequest,
        on_event: Callable[[PipelineEvent], None] | None = None,
    ) -> tuple[bool, JobSnapshot]:
        """Queue/start a detached background generation/resume job that survives client disconnects."""
        with self._lock:
            if self._running:
                return False, self.get_snapshot()
            self._running = True
            self._cancel_event.clear()

            job_id, output_dir, scratch_dir = self._prepare_job_dirs_and_snapshot(req)
            worker = threading.Thread(
                target=self._execute_job,
                args=(req, job_id, output_dir, scratch_dir, on_event),
                daemon=True,
                name=f"explainer-job-{job_id}",
            )
            self._worker_thread = worker
            worker.start()
            return True, self.get_snapshot()

    def run_job(
        self,
        req: JobRequest,
        on_event: Callable[[PipelineEvent], None] | None = None,
    ) -> JobOutcome:
        """Execute a single generation/resume job synchronously (guarded against concurrent runs)."""
        with self._lock:
            if self._running:
                return JobOutcome(
                    ok=False,
                    job_id="",
                    error="Another job is already running. Wait or click Stop first.",
                )
            self._running = True
            self._cancel_event.clear()
            job_id, output_dir, scratch_dir = self._prepare_job_dirs_and_snapshot(req)

        return self._execute_job(req, job_id, output_dir, scratch_dir, on_event)

    def _execute_job(
        self,
        req: JobRequest,
        job_id: str,
        output_dir: Path,
        scratch_dir: Path,
        on_event: Callable[[PipelineEvent], None] | None = None,
    ) -> JobOutcome:
        def _combined_callback(ev: PipelineEvent) -> None:
            self._update_snapshot_from_event(ev)
            if on_event is not None:
                on_event(ev)

        emitter = EventEmitter(
            job_id=job_id,
            log_file=output_dir / "log.txt",
            callback=_combined_callback,
        )

        # Load existing per-project checkpoint if resuming or editing
        ckpt = load_project_checkpoint(output_dir) or {}
        prev_req = dict(ckpt.get("request") or {})
        steps_done = dict(ckpt.get("completed_steps") or {})
        verified_set: set[int] = {int(x) for x in (steps_done.get("verified_scenes") or []) if str(x).isdigit()}
        draft_durations: dict[int, float] = {
            int(k): float(v) for k, v in (steps_done.get("draft_durations") or {}).items() if str(k).isdigit()
        }
        narration_set: set[int] = {int(x) for x in (steps_done.get("narration_scenes") or []) if str(x).isdigit()}
        render_set: set[int] = {int(x) for x in (steps_done.get("final_render_scenes") or []) if str(x).isdigit()}
        render_durations: dict[int, float] = {
            int(k): float(v) for k, v in (steps_done.get("render_durations") or {}).items() if str(k).isdigit()
        }

        # Determine setting invalidations when user edits parameters on an existing project
        if prev_req:
            if prev_req.get("quality") != req.quality:
                render_set.clear()
                render_durations.clear()
            if (
                prev_req.get("narration_enabled") != req.narration_enabled
                or prev_req.get("voice") != req.voice
            ):
                narration_set.clear()
                render_set.clear()
                render_durations.clear()

        force_stage = (req.force_from_stage or "").strip().lower()
        if force_stage == "storyboard":
            steps_done["storyboard"] = False
            verified_set.clear()
            narration_set.clear()
            render_set.clear()
        elif force_stage == "scenes":
            verified_set.clear()
            narration_set.clear()
            render_set.clear()
        elif force_stage == "narration":
            narration_set.clear()
            render_set.clear()
        elif force_stage == "render":
            render_set.clear()

        req_record = {
            "target_length_seconds": req.target_length_seconds,
            "quality": req.quality,
            "narration_enabled": req.narration_enabled,
            "voice": req.voice,
            "burn_subtitles": req.burn_subtitles,
            "audience_level": req.audience_level,
            "style": req.style,
            "max_fix_attempts": req.max_fix_attempts,
        }
        ckpt.update(
            {
                "job_id": job_id,
                "prompt": req.prompt,
                "request": req_record,
                "status": "running",
                "stage": "Planning",
                "progress": 0.02,
                "message": f"Running inside temp space: {output_dir}",
                "error": "",
                "updated_at": _utc_iso(),
            }
        )

        def _persist_ckpt(status: str = "running", stage: str = "Planning", progress: float = 0.0, message: str = "", error: str = "") -> None:
            ckpt["status"] = status
            ckpt["stage"] = stage
            ckpt["progress"] = progress
            ckpt["message"] = message
            ckpt["error"] = error
            ckpt["updated_at"] = _utc_iso()
            ckpt["completed_steps"] = {
                "storyboard": bool(steps_done.get("storyboard", False)),
                "verified_scenes": sorted(verified_set),
                "draft_durations": {str(k): v for k, v in sorted(draft_durations.items())},
                "narration_scenes": sorted(narration_set),
                "final_render_scenes": sorted(render_set),
                "render_durations": {str(k): v for k, v in sorted(render_durations.items())},
                "assembled": bool(steps_done.get("assembled", False)),
            }
            save_project_checkpoint(output_dir, ckpt)

        try:
            (output_dir / "prompt.txt").write_text(req.prompt, encoding="utf-8")
            _persist_ckpt("running", "Planning", 0.02, f"Starting job '{job_id}' inside temp space.")

            # Stage 1: Planning (use edited storyboard, saved checkpoint storyboard, or generate fresh)
            sb_path = output_dir / "storyboard.json"
            storyboard: Storyboard | None = None

            if req.edited_storyboard_json.strip():
                emitter.emit("Planning", 0.08, "Validating edited storyboard JSON...")
                storyboard = Storyboard.model_validate_json(req.edited_storyboard_json)
                sb_path.write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")
                steps_done["storyboard"] = True
            elif sb_path.exists() and force_stage != "storyboard":
                try:
                    storyboard = Storyboard.model_validate_json(sb_path.read_text(encoding="utf-8"))
                    emitter.emit(
                        "Planning",
                        0.12,
                        f"Resumed saved storyboard ({len(storyboard.scenes)} scenes) from checkpoint.",
                    )
                    steps_done["storyboard"] = True
                except Exception:
                    storyboard = None

            if storyboard is None:
                emitter.emit("Planning", 0.04, f"Starting job '{job_id}' inside temp space: {output_dir}")
                storyboard = plan_storyboard(
                    self.llm_manager.client,
                    self.config,
                    req.prompt,
                    target_seconds=req.target_length_seconds,
                    audience_level=req.audience_level,
                    style=req.style,
                    emitter=emitter,
                    cancel_event=self._cancel_event,
                )
                sb_path.write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")
                steps_done["storyboard"] = True

            self._record_storyboard(job_id, storyboard)
            _persist_ckpt("running", "Writing", 0.16, "Storyboard ready; checking/writing scenes...")

            # Stages 2..6: Writing, checking, fixing per scene (skip already verified scenes)
            total_scenes = len(storyboard.scenes)
            verified_codes: dict[int, str] = {}

            for idx, sc in enumerate(storyboard.scenes):
                check_cancelled(self._cancel_event)
                s_idx = sc.scene_index
                scene_file = output_dir / "scenes" / f"scene_{s_idx:02d}.py"
                base_prog = 0.16 + 0.42 * (idx / max(1, total_scenes))

                if s_idx in req.edited_scene_codes:
                    edited_src = req.edited_scene_codes[s_idx]
                    safety = check_manim_code(edited_src)
                    if not safety.ok:
                        raise RuntimeError(f"Edited Scene {s_idx} failed AST safety: {'; '.join(safety.errors)}")
                    scene_file.write_text(edited_src, encoding="utf-8")
                    verified_codes[s_idx] = edited_src
                    verified_set.add(s_idx)
                    draft_durations.setdefault(s_idx, sc.target_seconds)
                    narration_set.discard(s_idx)
                    render_set.discard(s_idx)
                    emitter.emit("Writing", base_prog, f"Applied user edits to Scene {s_idx}/{total_scenes} (AST verified).")
                    self._record_scene_code(job_id, s_idx, edited_src)
                    _persist_ckpt("running", "Writing", base_prog, f"Applied edits to Scene {s_idx}")
                    continue

                if scene_file.exists() and (s_idx in verified_set) and force_stage not in {"storyboard", "scenes"}:
                    existing_src = scene_file.read_text(encoding="utf-8")
                    if check_manim_code(existing_src).ok:
                        verified_codes[s_idx] = existing_src
                        draft_durations.setdefault(s_idx, sc.target_seconds)
                        emitter.emit(
                            "Writing",
                            base_prog,
                            f"Resumed verified Scene {s_idx}/{total_scenes} from checkpoint (skipped rewrite).",
                        )
                        self._record_scene_code(job_id, s_idx, existing_src)
                        continue

                emitter.emit(
                    "Writing",
                    base_prog,
                    f"Writing & verifying Scene {s_idx}/{total_scenes}: {sc.title}",
                )
                built = build_and_verify_scene(
                    self.llm_manager.client,
                    self.config,
                    storyboard,
                    sc,
                    scratch_dir,
                    max_fix_attempts=req.max_fix_attempts,
                    supports_vision=self.llm_manager.status.supports_vision,
                    emitter=emitter,
                    cancel_event=self._cancel_event,
                )
                storyboard.scenes[idx] = built.scene
                verified_codes[s_idx] = built.code
                draft_durations[s_idx] = built.draft_render.duration_seconds
                verified_set.add(s_idx)
                scene_file.write_text(built.code, encoding="utf-8")
                sb_path.write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")
                self._record_scene_code(job_id, s_idx, built.code)
                _persist_ckpt("running", "Writing", base_prog, f"Verified Scene {s_idx}/{total_scenes}")

            # Stage 7: CPU TTS Narration & pacing alignment
            check_cancelled(self._cancel_event)
            emitter.emit("Narration", 0.62, "Generating CPU voiceover narration and matching scene waits...")
            raw_audio_paths: dict[int, Path] = {}
            tuned_codes: dict[int, str] = {}

            for sc in storyboard.scenes:
                check_cancelled(self._cancel_event)
                s_idx = sc.scene_index
                raw_wav = output_dir / "audio_raw" / f"scene_{s_idx:02d}.wav"
                raw_wav.parent.mkdir(parents=True, exist_ok=True)
                scene_file = output_dir / "scenes" / f"scene_{s_idx:02d}.py"

                if raw_wav.exists() and (s_idx in narration_set) and force_stage not in {"storyboard", "scenes", "narration"}:
                    dur_s = measure_wav_duration(raw_wav) or sc.target_seconds
                    raw_audio_paths[s_idx] = raw_wav
                    if s_idx in req.edited_scene_codes or not scene_file.exists():
                        tuned = adjust_scene_waits_for_audio(
                            verified_codes[s_idx],
                            draft_durations.get(s_idx, sc.target_seconds),
                            dur_s,
                        )
                        if not check_manim_code(tuned).ok:
                            tuned = verified_codes[s_idx]
                        scene_file.write_text(tuned, encoding="utf-8")
                    else:
                        tuned = scene_file.read_text(encoding="utf-8")
                    tuned_codes[s_idx] = tuned
                    self._record_scene_code(job_id, s_idx, tuned)
                    continue

                aud_res = self.narrator.synthesize_scene(
                    s_idx,
                    sc.narration,
                    raw_wav,
                    enabled=req.narration_enabled,
                    voice=req.voice,
                    fallback_seconds=sc.target_seconds,
                )
                raw_audio_paths[s_idx] = aud_res.wav_path
                tuned = adjust_scene_waits_for_audio(
                    verified_codes[s_idx],
                    draft_durations.get(s_idx, sc.target_seconds),
                    aud_res.duration_seconds,
                )
                if not check_manim_code(tuned).ok:
                    tuned = verified_codes[s_idx]
                tuned_codes[s_idx] = tuned
                scene_file.write_text(tuned, encoding="utf-8")
                narration_set.add(s_idx)
                self._record_scene_code(job_id, s_idx, tuned)
                _persist_ckpt("running", "Narration", 0.68, f"Audio & waits matched for Scene {s_idx}/{total_scenes}")

            # Stage 8: Parallel Final Render at chosen quality (skip scenes already rendered cleanly)
            check_cancelled(self._cancel_event)
            final_timeout = int(self.config.pipeline.get("final_render_timeout_seconds", 240))
            max_workers = int(self.config.pipeline.get("max_parallel_renders", 4))
            renders_dir = output_dir / "renders"
            renders_dir.mkdir(parents=True, exist_ok=True)

            final_renders: dict[int, RenderResult] = {}
            to_render: dict[int, str] = {}
            for sc in storyboard.scenes:
                idx = sc.scene_index
                saved_mp4 = renders_dir / f"scene_{idx:02d}.mp4"
                if (
                    saved_mp4.exists()
                    and saved_mp4.stat().st_size > 0
                    and idx in render_set
                    and force_stage not in {"storyboard", "scenes", "narration", "render"}
                ):
                    dur = render_durations.get(idx) or probe_media_duration(saved_mp4) or sc.target_seconds
                    final_renders[idx] = RenderResult(
                        ok=True, scene_index=idx, video_path=saved_mp4, duration_seconds=dur
                    )
                else:
                    to_render[idx] = tuned_codes[idx]

            if to_render:
                emitter.emit(
                    "Final render",
                    0.72,
                    f"Rendering {len(to_render)} scene(s) at {req.quality} across CPU cores...",
                )
                newly_rendered = render_scenes_parallel(
                    to_render,
                    scratch_dir,
                    quality=req.quality,
                    timeout_seconds=final_timeout,
                    max_workers=max_workers,
                    inject_lint=False,
                    cancel_event=self._cancel_event,
                )
                final_renders.update(newly_rendered)
            else:
                emitter.emit("Final render", 0.84, "Resumed all scene renders from checkpoint.")

            scene_video_paths: dict[int, Path] = {}
            for sc in storyboard.scenes:
                idx = sc.scene_index
                rr = final_renders[idx]
                if not rr.ok or rr.video_path is None:
                    emitter.emit("Final render", 0.78, f"Retrying Scene {idx} final render without wait edit...")
                    retry_map = render_scenes_parallel(
                        {idx: verified_codes[idx]},
                        scratch_dir,
                        quality=req.quality,
                        timeout_seconds=final_timeout,
                        max_workers=1,
                        inject_lint=False,
                        cancel_event=self._cancel_event,
                    )
                    rr = retry_map[idx]
                    final_renders[idx] = rr
                if not rr.ok or rr.video_path is None:
                    raise RuntimeError(f"Final render failed for Scene {idx}:\n{rr.stderr_tail}")

                saved_mp4 = renders_dir / f"scene_{idx:02d}.mp4"
                if rr.video_path.resolve() != saved_mp4.resolve():
                    shutil.copy2(rr.video_path, saved_mp4)
                render_set.add(idx)
                render_durations[idx] = rr.duration_seconds
                scene_video_paths[idx] = saved_mp4
                _persist_ckpt("running", "Final render", 0.84, f"Final render cached for Scene {idx}/{total_scenes}")

            # Stage 9: Gentle audio time-stretch (0.9x..1.1x) + FFmpeg assembly
            check_cancelled(self._cancel_event)
            emitter.emit("Assembling", 0.88, "Time-stretching audio sync, concatenating scenes, and burning subtitles...")
            tempo_min = float(self.config.tts.get("tempo_min", 0.9))
            tempo_max = float(self.config.tts.get("tempo_max", 1.1))
            synced_audios: dict[int, Path] = {}

            for sc in storyboard.scenes:
                idx = sc.scene_index
                synced_wav = output_dir / "audio" / f"scene_{idx:02d}.wav"
                vid_dur = final_renders[idx].duration_seconds
                time_stretch_audio_to_match(
                    raw_audio_paths[idx],
                    synced_wav,
                    vid_dur,
                    tempo_min=tempo_min,
                    tempo_max=tempo_max,
                )
                synced_audios[idx] = synced_wav

            manifest = assemble_final_video(
                storyboard,
                req.prompt,
                scene_video_paths,
                synced_audios,
                output_dir,
                scratch_dir,
                quality=req.quality,
                burn_subtitles=req.burn_subtitles,
                backend_info={
                    "backend": self.llm_manager.status.active_backend,
                    "model": self.llm_manager.status.served_model_id,
                    "tokens_per_second": self.llm_manager.status.tokens_per_second,
                },
            )

            removed = enforce_retention(
                self.config.paths,
                max_videos=self.config.max_videos,
                max_storage_gb=self.config.max_storage_gb,
            )
            if removed:
                emitter.emit("Done", 0.98, f"Retention cleaned {len(removed)} older temp video bundle(s).")

            steps_done["assembled"] = True
            _persist_ckpt("done", "Done", 1.0, f"Completed! Video saved in temp space: {manifest['final_video']}")
            emitter.emit("Done", 1.0, f"Completed! Video saved in temp space: {manifest['final_video']}")

            final_vid = str(manifest["final_video"])
            with self._lock:
                self._snapshot.status = "done"
                self._snapshot.stage = "Done"
                self._snapshot.progress = 1.0
                self._snapshot.message = "Explainer video ready in Kaggle temporary space!"
                self._snapshot.final_video_path = final_vid
                self._snapshot.storyboard_json = storyboard.model_dump_json(indent=2)
                self._snapshot.scene_codes = dict(tuned_codes)
                self._snapshot.manifest = dict(manifest)
                self._snapshot.token_tail = ""
                self._snapshot.error = ""
                self._snapshot.sb_seq += 1
                self._snapshot.code_seq += 1
                self._snapshot.video_seq += 1
                self._snapshot.seq += 1
                self._snapshot.updated_at = _utc_iso()
                self._flush_snapshot_locked(force=True)

            return JobOutcome(
                ok=True,
                job_id=job_id,
                output_dir=output_dir,
                final_video_path=Path(manifest["final_video"]),
                storyboard=storyboard,
                scene_codes=tuned_codes,
                manifest=manifest,
            )

        except CancellationError:
            # Preserve output_dir & checkpoint.json so user can continue or edit later!
            pause_msg = "Stopped cleanly — partial progress saved in Kaggle temp space (click Continue Project anytime)."
            _persist_ckpt("stopped", self.get_snapshot().stage, self.get_snapshot().progress, pause_msg, error="Stopped by user.")
            emitter.emit("Done", 1.0, pause_msg)
            with self._lock:
                self._snapshot.status = "cancelled"
                self._snapshot.stage = "Done"
                self._snapshot.progress = 1.0
                self._snapshot.message = pause_msg
                self._snapshot.error = "Stopped by user (resumable)."
                self._snapshot.token_tail = ""
                self._snapshot.seq += 1
                self._snapshot.updated_at = _utc_iso()
                self._flush_snapshot_locked(force=True)
            return JobOutcome(ok=False, job_id=job_id, output_dir=output_dir, cancelled=True, error="Cancelled by user.")
        except Exception as exc:
            logger.exception("Pipeline job %s failed.", job_id)
            _persist_ckpt("error", self.get_snapshot().stage, self.get_snapshot().progress, "Stopped with error (resumable/editable).", error=str(exc))
            emitter.emit("Done", 1.0, f"Failed: {exc}")
            with self._lock:
                self._snapshot.status = "error"
                self._snapshot.stage = "Done"
                self._snapshot.progress = 1.0
                self._snapshot.message = "Stopped (saved checkpoint ready to edit & continue)."
                self._snapshot.error = str(exc)
                self._snapshot.token_tail = ""
                self._snapshot.seq += 1
                self._snapshot.updated_at = _utc_iso()
                self._flush_snapshot_locked(force=True)
            return JobOutcome(
                ok=False,
                job_id=job_id,
                output_dir=output_dir,
                error=str(exc),
            )
        finally:
            cleanup_scratch(scratch_dir)
            with self._lock:
                self._running = False
                self._worker_thread = None
