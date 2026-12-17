"""Pipeline job queue and end-to-end 10-stage orchestrator."""

from __future__ import annotations

import logging
import shutil
import threading
from dataclasses import dataclass, field
from pathlib import Path
from queue import Queue
from typing import Any, Callable

from app.config import AppConfig
from app.llm.manager import LLMManager
from app.pipeline.assemble import assemble_final_video
from app.pipeline.events import CancellationError, EventEmitter, PipelineEvent, check_cancelled
from app.pipeline.fixer import build_and_verify_scene
from app.pipeline.narrate import (
    NarratorEngine,
    adjust_scene_waits_for_audio,
    time_stretch_audio_to_match,
)
from app.pipeline.planner import Storyboard, plan_storyboard
from app.pipeline.render import render_scenes_parallel
from app.safety import check_manim_code
from app.storage import cleanup_scratch, create_job_dirs, enforce_retention

logger = logging.getLogger("explainer.pipeline.orchestrator")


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


class ExplainerOrchestrator:
    """Runs one explainer video generation job at a time with live events & Stop support."""

    def __init__(self, config: AppConfig, llm_manager: LLMManager) -> None:
        self.config = config
        self.llm_manager = llm_manager
        self.narrator = NarratorEngine(config)
        self._lock = threading.Lock()
        self._cancel_event = threading.Event()
        self._running = False
        self._queue: Queue[tuple[JobRequest, Callable[[PipelineEvent], None] | None]] = Queue()

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def cancel_current(self) -> None:
        self._cancel_event.set()

    def run_job(
        self,
        req: JobRequest,
        on_event: Callable[[PipelineEvent], None] | None = None,
    ) -> JobOutcome:
        """Execute a single generation job synchronously (guarded against concurrent runs)."""
        with self._lock:
            if self._running:
                return JobOutcome(
                    ok=False,
                    job_id="",
                    error="Another job is already running. Wait or click Stop first.",
                )
            self._running = True
            self._cancel_event.clear()

        job_id, output_dir, scratch_dir = create_job_dirs(self.config.paths, req.prompt)
        emitter = EventEmitter(
            job_id=job_id,
            log_file=output_dir / "log.txt",
            callback=on_event,
        )

        try:
            emitter.emit("Planning", 0.02, f"Starting job '{job_id}' inside temp space: {output_dir}")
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

            total_scenes = len(storyboard.scenes)
            verified_codes: dict[int, str] = {}
            draft_durations: dict[int, float] = {}

            for idx, sc in enumerate(storyboard.scenes):
                check_cancelled(self._cancel_event)
                base_prog = 0.16 + 0.42 * (idx / max(1, total_scenes))
                emitter.emit(
                    "Writing",
                    base_prog,
                    f"Writing & verifying Scene {sc.scene_index}/{total_scenes}: {sc.title}",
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
                verified_codes[built.scene.scene_index] = built.code
                draft_durations[built.scene.scene_index] = built.draft_render.duration_seconds

            # Stage 7: CPU TTS Narration & pacing alignment
            check_cancelled(self._cancel_event)
            emitter.emit("Narration", 0.62, "Generating CPU voiceover narration and matching scene waits...")
            raw_audio_paths: dict[int, Path] = {}
            tuned_codes: dict[int, str] = {}

            for sc in storyboard.scenes:
                check_cancelled(self._cancel_event)
                raw_wav = scratch_dir / f"raw_scene_{sc.scene_index:02d}.wav"
                aud_res = self.narrator.synthesize_scene(
                    sc.scene_index,
                    sc.narration,
                    raw_wav,
                    enabled=req.narration_enabled,
                    voice=req.voice,
                    fallback_seconds=sc.target_seconds,
                )
                raw_audio_paths[sc.scene_index] = aud_res.wav_path
                tuned = adjust_scene_waits_for_audio(
                    verified_codes[sc.scene_index],
                    draft_durations.get(sc.scene_index, sc.target_seconds),
                    aud_res.duration_seconds,
                )
                if not check_manim_code(tuned).ok:
                    tuned = verified_codes[sc.scene_index]
                tuned_codes[sc.scene_index] = tuned
                scene_out = output_dir / "scenes" / f"scene_{sc.scene_index:02d}.py"
                scene_out.write_text(tuned, encoding="utf-8")

            # Stage 8: Parallel Final Render at chosen quality
            check_cancelled(self._cancel_event)
            emitter.emit("Final render", 0.72, f"Rendering {total_scenes} scenes at {req.quality} across CPU cores...")
            final_timeout = int(self.config.pipeline.get("final_render_timeout_seconds", 240))
            max_workers = int(self.config.pipeline.get("max_parallel_renders", 4))
            final_renders = render_scenes_parallel(
                tuned_codes,
                scratch_dir,
                quality=req.quality,
                timeout_seconds=final_timeout,
                max_workers=max_workers,
                inject_lint=False,
                cancel_event=self._cancel_event,
            )

            # Fallback to verified un-tuned scene if wait-tuning caused an unexpected render issue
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
                scene_video_paths[idx] = rr.video_path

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

            emitter.emit("Done", 1.0, f"Completed! Video saved in temp space: {manifest['final_video']}")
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
            emitter.emit("Done", 1.0, "Job cancelled cleanly by user.")
            shutil.rmtree(output_dir, ignore_errors=True)
            return JobOutcome(ok=False, job_id=job_id, cancelled=True, error="Cancelled by user.")
        except Exception as exc:
            logger.exception("Pipeline job %s failed.", job_id)
            emitter.emit("Done", 1.0, f"Failed: {exc}")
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
