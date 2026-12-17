"""Integration tests for Mock-LLM server, planner, writer, UI builder, and pipeline."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app.config import load_config
from app.llm.manager import LLMManager
from app.pipeline.assemble import write_srt_file
from app.pipeline.narrate import (
    adjust_scene_waits_for_audio,
    measure_wav_duration,
    write_silence_wav,
)
from app.pipeline.orchestrator import ExplainerOrchestrator, JobRequest
from app.pipeline.planner import plan_storyboard
from app.pipeline.writer import write_scene_code
from app.safety import check_manim_code
from app.ui import create_ui


def _pick_free_port() -> int:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def test_mock_llm_planner_writer_and_ui_smoke(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEMP_ROOT", str(tmp_path))
    monkeypatch.setenv("MOCK_LLM", "1")
    monkeypatch.setenv("LLM_PORT", str(_pick_free_port()))

    cfg = load_config()
    mgr = LLMManager(cfg)
    status = mgr.start()
    try:
        assert status.active_backend == "mock"
        assert status.tokens_per_second > 0

        sb = plan_storyboard(
            mgr.client,
            cfg,
            "How does gradient descent work?",
            target_seconds=45,
            audience_level="beginner",
            style="Midnight",
        )
        assert 4 <= len(sb.scenes) <= 8

        for sc in sb.scenes:
            code = write_scene_code(mgr.client, cfg, sb, sc)
            safety = check_manim_code(code)
            assert safety.ok, f"Mock scene {sc.scene_index} failed safety: {safety.errors}"
            tuned = adjust_scene_waits_for_audio(code, 6.0, 9.0)
            assert check_manim_code(tuned).ok

        orch = ExplainerOrchestrator(cfg, mgr)
        demo, style_kwargs = create_ui(cfg, mgr, orch)
        assert demo is not None
        assert isinstance(style_kwargs, dict)

        # Verify Gradio server actually launches cleanly without theme/css kwargs errors
        import httpx

        ui_port = _pick_free_port()
        demo.launch(
            server_name="127.0.0.1",
            server_port=ui_port,
            share=False,
            prevent_thread_lock=True,
            allowed_paths=[str(cfg.paths.namespace_root), str(cfg.paths.temp_root)],
            **style_kwargs,
        )
        try:
            resp = httpx.get(f"http://127.0.0.1:{ui_port}/", timeout=10.0)
            assert resp.status_code == 200
        finally:
            demo.close()

        # Verify WAV silence synthesis & SRT generation helpers
        wav_path = tmp_path / "test_scene.wav"
        dur = write_silence_wav(wav_path, 2.5)
        assert abs(dur - 2.5) < 0.05
        assert abs(measure_wav_duration(wav_path) - 2.5) < 0.05

        srt_path = tmp_path / "subtitles.srt"
        write_srt_file([(0.0, 2.5, "Hello world.")], srt_path)
        assert "00:00:00,000 --> 00:00:02,500" in srt_path.read_text(encoding="utf-8")
    finally:
        mgr.stop()


def test_end_to_end_mock_render_if_manim_present(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    try:
        import manim  # noqa: F401
    except ImportError:
        pytest.skip("manim is not installed in local test environment")
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed in local test environment")

    monkeypatch.setenv("TEMP_ROOT", str(tmp_path))
    monkeypatch.setenv("MOCK_LLM", "1")
    monkeypatch.setenv("LLM_PORT", str(_pick_free_port()))

    cfg = load_config()
    mgr = LLMManager(cfg)
    mgr.start()
    try:
        orch = ExplainerOrchestrator(cfg, mgr)
        outcome = orch.run_job(
            JobRequest(
                prompt="How does gradient descent work?",
                target_length_seconds=30,
                quality="480p15",
                narration_enabled=False,
                burn_subtitles=False,
            )
        )
        assert outcome.ok, f"Mock end-to-end run failed: {outcome.error}"
        assert outcome.final_video_path and outcome.final_video_path.exists()
        assert str(outcome.final_video_path).startswith(str(tmp_path))
    finally:
        mgr.stop()


def test_lint_wrapper_formats_and_parses_cleanly(tmp_path: Path) -> None:
    import ast
    from app.pipeline.lint import build_lint_wrapped_source

    sample = (
        "from manim import *\n\n"
        "class Scene1(Scene):\n"
        "    def construct(self):\n"
        "        self.play(FadeIn(Text('Hi')))\n"
        "        self.wait(0.5)\n"
    )
    wrapped, cls_name = build_lint_wrapped_source(sample, "Scene1", tmp_path / "lint_warnings.json")
    assert cls_name == "LintScene1"
    assert "{fw:.2f}" in wrapped and "{fh:.2f}" in wrapped
    ast.parse(wrapped)


def test_detached_job_snapshot_persistence_and_ui_reconnect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from types import SimpleNamespace
    import httpx
    from app.pipeline.orchestrator import JobSnapshot
    from app.storage import load_active_job_state, save_active_job_state

    monkeypatch.setenv("TEMP_ROOT", str(tmp_path))
    monkeypatch.setenv("MOCK_LLM", "1")
    monkeypatch.setenv("LLM_PORT", str(_pick_free_port()))

    cfg = load_config()
    mgr = LLMManager(cfg)
    mgr.start()
    try:
        # Mock render_scenes_parallel / build_and_verify_scene / assemble_final_video so full detached
        # lifecycle runs locally without requiring Manim or FFmpeg binaries.
        import app.pipeline.orchestrator as orch_mod
        from app.pipeline.render import RenderResult

        fake_mp4 = tmp_path / "fake_scene.mp4"
        fake_mp4.write_bytes(b"ftypmp42")

        def _fake_build(client, config, sb, sc, scratch_dir, **kwargs):
            return SimpleNamespace(
                scene=sc,
                code=f"from manim import *\nclass Scene{sc.scene_index}(Scene):\n    def construct(self):\n        self.wait(1)\n",
                draft_render=RenderResult(ok=True, scene_index=sc.scene_index, video_path=fake_mp4, duration_seconds=4.0),
            )

        def _fake_render_parallel(scene_codes, scratch_dir, **kwargs):
            return {
                idx: RenderResult(ok=True, scene_index=idx, video_path=fake_mp4, duration_seconds=4.0)
                for idx in scene_codes
            }

        def _fake_stretch(in_wav, out_wav, target_s, **kwargs):
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            out_wav.write_bytes(in_wav.read_bytes())

        def _fake_assemble(sb, prompt, vids, auds, output_dir, scratch_dir, **kwargs):
            final_vid = output_dir / "final.mp4"
            final_vid.write_bytes(b"ftypisom")
            (output_dir / "storyboard.json").write_text(sb.model_dump_json(indent=2), encoding="utf-8")
            return {
                "title": sb.title,
                "prompt": prompt,
                "duration_seconds": 16.0,
                "final_video": str(final_vid),
            }

        monkeypatch.setattr(orch_mod, "build_and_verify_scene", _fake_build)
        monkeypatch.setattr(orch_mod, "render_scenes_parallel", _fake_render_parallel)
        monkeypatch.setattr(orch_mod, "time_stretch_audio_to_match", _fake_stretch)
        monkeypatch.setattr(orch_mod, "assemble_final_video", _fake_assemble)

        orch = ExplainerOrchestrator(cfg, mgr)
        req = JobRequest(
            prompt="How does attention work in transformers?",
            target_length_seconds=30,
            quality="480p15",
            narration_enabled=False,
            burn_subtitles=False,
        )
        started, initial_snap = orch.submit_job(req)
        assert started is True
        assert initial_snap.status == "running"

        # Second submit while active must not clobber or start a duplicate job
        started_dup, dup_snap = orch.submit_job(req)
        assert started_dup is False
        assert dup_snap.job_id == initial_snap.job_id

        deadline = time.monotonic() + 15.0
        while orch.is_running and time.monotonic() < deadline:
            time.sleep(0.05)

        final_snap = orch.get_snapshot()
        assert final_snap.status == "done", f"Unexpected final status: {final_snap}"
        assert final_snap.final_video_path and Path(final_snap.final_video_path).exists()
        assert len(final_snap.scene_codes) >= 4
        assert '"title"' in final_snap.storyboard_json

        # Verify persisted disk snapshot survives complete orchestrator reconstruction (tab reopen / reload)
        persisted = load_active_job_state(cfg.paths)
        assert persisted is not None and persisted["job_id"] == final_snap.job_id

        orch_reloaded = ExplainerOrchestrator(cfg, mgr)
        reloaded_snap = orch_reloaded.get_snapshot()
        assert reloaded_snap.status == "done"
        assert reloaded_snap.prompt == req.prompt
        assert reloaded_snap.final_video_path == final_snap.final_video_path
        assert len(reloaded_snap.log_lines) >= 3

        from app.storage import record_video_download
        from app.ui import _library_state_raw

        gal_pre, dd_pre, def_pre, sum_pre, inv_pre = _library_state_raw(cfg)
        assert def_pre == final_snap.job_id
        assert "1** Generated" in sum_pre and "0** Downloaded" in sum_pre
        assert "Not Downloaded Yet" in inv_pre

        assert record_video_download(cfg.paths, final_snap.final_video_path, via="direct_mp4")
        gal_post, dd_post, _, sum_post, inv_post = _library_state_raw(cfg)
        assert "1** Downloaded" in sum_post
        assert "Downloaded &check;" in inv_post
        assert any("Downloaded ✓" in label for label, _ in dd_post)

        # Verify UI builds & serves resilience script + sync controls + library inventory cleanly
        demo, style_kwargs = create_ui(cfg, mgr, orch_reloaded)
        ui_port = _pick_free_port()
        demo.launch(
            server_name="127.0.0.1",
            server_port=ui_port,
            share=False,
            prevent_thread_lock=True,
            allowed_paths=[str(cfg.paths.namespace_root), str(cfg.paths.temp_root)],
            **style_kwargs,
        )
        try:
            html_page = httpx.get(f"http://127.0.0.1:{ui_port}/", timeout=10.0).text
            assert "studio-sync-btn" in html_page
            assert "studio-conn-pill" in html_page
            assert "__explainerReconnectInstalled" in html_page
            assert "Refresh Library" in html_page
            assert "Continue Project" in html_page
            assert "Continue / Apply Edits" in html_page
        finally:
            demo.close()

        # Verify crashed mid-job disk state recovers cleanly as interrupted rather than wedging new jobs
        stale = JobSnapshot(
            seq=42,
            job_id="crashed_job",
            status="running",
            stage="Writing",
            progress=0.35,
            prompt="Interrupted prompt",
            log_lines=["[10:00:00] [Writing] Working..."],
        )
        save_active_job_state(cfg.paths, stale.to_dict())
        orch_recovered = ExplainerOrchestrator(cfg, mgr)
        rec_snap = orch_recovered.get_snapshot()
        assert rec_snap.status == "interrupted"
        assert orch_recovered.is_running is False
        assert rec_snap.prompt == "Interrupted prompt"
    finally:
        mgr.stop()


def test_stop_preserves_checkpoint_resumes_and_applies_edits_and_adopts_llm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import time
    from types import SimpleNamespace
    import app.pipeline.orchestrator as orch_mod
    from app.pipeline.render import RenderResult
    from app.storage import list_unfinished_projects, load_project_bundle
    from app.ui import _parse_edited_scene_codes

    monkeypatch.setenv("TEMP_ROOT", str(tmp_path))
    monkeypatch.setenv("MOCK_LLM", "1")
    monkeypatch.setenv("LLM_PORT", str(_pick_free_port()))

    cfg = load_config()
    mgr = LLMManager(cfg)
    mgr.start()
    try:
        # Also verify non-mock LLMManager.start() adopts an already-running OpenAI endpoint on llm_port
        cfg_real = load_config()
        cfg_real.mock_llm = False
        mgr_adopt = LLMManager(cfg_real)
        adopted_status = mgr_adopt.start()
        assert adopted_status.active_backend == "existing"
        assert adopted_status.tokens_per_second > 0
        mgr_adopt.stop()

        fake_mp4 = tmp_path / "fake_scene_resume.mp4"
        fake_mp4.write_bytes(b"ftypmp42")
        built_calls: list[int] = []
        plan_calls = {"count": 0}
        orig_plan = orch_mod.plan_storyboard

        def _counting_plan(*args, **kwargs):
            plan_calls["count"] += 1
            return orig_plan(*args, **kwargs)

        orch = ExplainerOrchestrator(cfg, mgr)

        def _cancel_at_scene_3(client, config, sb, sc, scratch_dir, **kwargs):
            if sc.scene_index == 3:
                orch.cancel_current()
                raise orch_mod.CancellationError("Simulated stop at scene 3")
            built_calls.append(sc.scene_index)
            return SimpleNamespace(
                scene=sc,
                code=f"from manim import *\nclass Scene{sc.scene_index}(Scene):\n    def construct(self):\n        self.wait(1)\n",
                draft_render=RenderResult(ok=True, scene_index=sc.scene_index, video_path=fake_mp4, duration_seconds=4.0),
            )

        def _fake_render_parallel(scene_codes, scratch_dir, **kwargs):
            return {
                idx: RenderResult(ok=True, scene_index=idx, video_path=fake_mp4, duration_seconds=4.0)
                for idx in scene_codes
            }

        def _fake_stretch(in_wav, out_wav, target_s, **kwargs):
            out_wav.parent.mkdir(parents=True, exist_ok=True)
            out_wav.write_bytes(in_wav.read_bytes())

        def _fake_assemble(sb, prompt, vids, auds, output_dir, scratch_dir, **kwargs):
            final_vid = output_dir / "final.mp4"
            final_vid.write_bytes(b"ftypisom")
            (output_dir / "storyboard.json").write_text(sb.model_dump_json(indent=2), encoding="utf-8")
            return {
                "title": sb.title,
                "prompt": prompt,
                "duration_seconds": 16.0,
                "final_video": str(final_vid),
            }

        monkeypatch.setattr(orch_mod, "plan_storyboard", _counting_plan)
        monkeypatch.setattr(orch_mod, "build_and_verify_scene", _cancel_at_scene_3)
        monkeypatch.setattr(orch_mod, "render_scenes_parallel", _fake_render_parallel)
        monkeypatch.setattr(orch_mod, "time_stretch_audio_to_match", _fake_stretch)
        monkeypatch.setattr(orch_mod, "assemble_final_video", _fake_assemble)

        req = JobRequest(
            prompt="How do Fourier transforms decompose signals?",
            target_length_seconds=30,
            quality="480p15",
            narration_enabled=False,
            burn_subtitles=False,
        )
        outcome_stopped = orch.run_job(req)
        assert outcome_stopped.cancelled is True
        assert outcome_stopped.output_dir and outcome_stopped.output_dir.exists()
        assert plan_calls["count"] == 1
        assert built_calls == [1, 2]

        unfinished = list_unfinished_projects(cfg.paths)
        assert len(unfinished) == 1
        pend_id = unfinished[0]["id"]
        assert unfinished[0]["status"] == "stopped"
        assert unfinished[0]["verified_scenes"] == [1, 2]

        # Now resume: storyboard & scenes 1..2 MUST be skipped, only scenes 3..N run!
        resumed_calls: list[int] = []

        def _resume_build(client, config, sb, sc, scratch_dir, **kwargs):
            resumed_calls.append(sc.scene_index)
            return SimpleNamespace(
                scene=sc,
                code=f"from manim import *\nclass Scene{sc.scene_index}(Scene):\n    def construct(self):\n        self.wait(1)\n",
                draft_render=RenderResult(ok=True, scene_index=sc.scene_index, video_path=fake_mp4, duration_seconds=4.0),
            )

        monkeypatch.setattr(orch_mod, "build_and_verify_scene", _resume_build)
        resumed_req = JobRequest(
            prompt=req.prompt,
            target_length_seconds=30,
            quality="480p15",
            narration_enabled=False,
            burn_subtitles=False,
            resume_job_id=pend_id,
        )
        started, _ = orch.submit_job(resumed_req)
        assert started is True
        deadline = time.monotonic() + 15.0
        while orch.is_running and time.monotonic() < deadline:
            time.sleep(0.05)

        assert plan_calls["count"] == 1  # Storyboard reused!
        assert 1 not in resumed_calls and 2 not in resumed_calls
        assert 3 in resumed_calls and 4 in resumed_calls
        assert list_unfinished_projects(cfg.paths) == []

        done_bundle = load_project_bundle(cfg.paths, pend_id)
        assert done_bundle and done_bundle["completed"] is True

        # Now test editing Scene 1 code + parsing multi-scene editor format & re-rendering cleanly
        edited_editor_text = (
            "# === Scene 1 ===\n"
            "from manim import *\n\n"
            "class Scene1(Scene):\n"
            "    def construct(self):\n"
            "        self.play(Write(Text('Edited Title')))\n"
            "        self.wait(1.5)\n"
        )
        parsed = _parse_edited_scene_codes(edited_editor_text)
        assert 1 in parsed and "Edited Title" in parsed[1]

        resumed_calls.clear()
        edit_req = JobRequest(
            prompt=req.prompt,
            target_length_seconds=30,
            quality="480p15",
            narration_enabled=False,
            burn_subtitles=False,
            resume_job_id=pend_id,
            edited_scene_codes=parsed,
            force_from_stage="render",
        )
        edit_outcome = orch.run_job(edit_req)
        assert edit_outcome.ok is True
        assert resumed_calls == []  # No LLM scene regeneration triggered!
        assert "Edited Title" in (Path(done_bundle["dir"]) / "scenes" / "scene_01.py").read_text(encoding="utf-8")
    finally:
        mgr.stop()
