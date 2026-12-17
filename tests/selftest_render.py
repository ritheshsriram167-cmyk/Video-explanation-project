"""Standalone Manim CE self-test render (no LLM required)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

from app.config import load_config
from app.pipeline.render import render_scene_subprocess
from app.safety import check_manim_code

SELFTEST_SCENE = """from manim import *


class Scene1(Scene):
    def construct(self):
        self.camera.background_color = "#0B0F1A"
        title = Text("Self-Test OK", font_size=48, color=WHITE).to_edge(UP, buff=0.6)
        box = RoundedRectangle(corner_radius=0.2, width=3.5, height=1.6, color="#3B82F6", stroke_width=4)
        lbl = Text("ManimCE Ready", font_size=32, color="#FACC15").move_to(box)
        grp = VGroup(box, lbl)
        self.play(Write(title), Create(grp), run_time=0.8)
        self.wait(0.6)
"""


def run_selftest(scratch_dir: Path | None = None) -> Path:
    cfg = load_config()
    target_scratch = scratch_dir or cfg.paths.scratch
    safety = check_manim_code(SELFTEST_SCENE)
    if not safety.ok:
        raise RuntimeError(f"Self-test scene failed AST safety: {safety.errors}")

    res = render_scene_subprocess(
        1,
        SELFTEST_SCENE,
        target_scratch,
        quality="480p15",
        timeout_seconds=120,
        inject_lint=True,
    )
    if not res.ok or res.video_path is None:
        raise RuntimeError(f"Self-test Manim render failed:\n{res.stderr_tail}")
    if res.lint_warnings:
        raise RuntimeError(f"Self-test triggered unexpected layout warnings: {res.lint_warnings}")
    return res.video_path


if __name__ == "__main__":
    if not shutil.which("ffmpeg"):
        print("ffmpeg not found in PATH; install system dependencies first.", file=sys.stderr)
        sys.exit(1)
    mp4 = run_selftest()
    print(f"Manim self-test passed: {mp4}")
