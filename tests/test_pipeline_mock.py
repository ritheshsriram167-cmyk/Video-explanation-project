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
