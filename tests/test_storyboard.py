"""Unit tests for Storyboard Pydantic validation, thinking tag stripping, and temp storage."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import load_config
from app.llm.client import strip_thinking_tags
from app.pipeline.planner import Storyboard, extract_json_block
from app.storage import (
    create_job_dirs,
    delete_video_bundle,
    enforce_retention,
    format_temp_space_markdown,
    list_video_bundles,
    scan_temp_space,
)


def _sample_scene(i: int) -> dict:
    return {
        "scene_index": i,
        "title": f"Step {i}",
        "narration": "This scene explains a clear intuitive idea in two crisp sentences. Watch how the shapes connect.",
        "visual_elements": ["Title text", "Highlighted card"],
        "animation_beats": ["Write heading", "FadeIn card"],
        "target_seconds": 8.0,
        "takeaway": f"Takeaway {i} stays clear.",
    }


def test_storyboard_schema_validates_and_normalizes() -> None:
    payload = {
        "title": "Visualizing Gradient Descent",
        "audience_level": "beginner",
        "style": "Midnight",
        "scenes": [_sample_scene(10 + i) for i in range(4)],
    }
    sb = Storyboard.model_validate(payload)
    assert [s.scene_index for s in sb.scenes] == [1, 2, 3, 4]


def test_storyboard_rejects_too_few_or_too_many_scenes() -> None:
    with pytest.raises(ValidationError):
        Storyboard.model_validate(
            {"title": "Short", "scenes": [_sample_scene(1), _sample_scene(2)]}
        )
    with pytest.raises(ValidationError):
        Storyboard.model_validate(
            {"title": "Long", "scenes": [_sample_scene(i) for i in range(1, 10)]}
        )


def test_extract_json_and_strip_thinking_tags() -> None:
    raw = """<think>Let me carefully plan 4 scenes first.</think>
```json
{"a": 1, "b": {"c": 2}}
```"""
    cleaned, thoughts = strip_thinking_tags(raw)
    assert "Let me carefully plan" in thoughts
    assert "<think>" not in cleaned
    parsed = json.loads(extract_json_block(cleaned))
    assert parsed == {"a": 1, "b": {"c": 2}}


def test_temp_storage_scanner_and_retention(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TEMP_ROOT", str(tmp_path))
    monkeypatch.setenv("MODEL_ID", "Qwen/Custom-Test-MoE")
    cfg = load_config()
    assert cfg.model_id == "Qwen/Custom-Test-MoE"
    assert str(cfg.paths.temp_root) == str(tmp_path)

    for idx in range(3):
        job_id, out_dir, _ = create_job_dirs(cfg.paths, f"Topic {idx}")
        (out_dir / "final.mp4").write_bytes(b"0" * 1024)
        (out_dir / "prompt.txt").write_text(f"Topic {idx}", encoding="utf-8")
        (out_dir / "manifest.json").write_text(
            json.dumps({"title": f"Topic {idx}", "prompt": f"Topic {idx}", "duration_seconds": 5.0}),
            encoding="utf-8",
        )

    bundles = list_video_bundles(cfg.paths)
    assert len(bundles) == 3

    report = scan_temp_space(cfg.paths)
    assert report.videos_count == 3
    md = format_temp_space_markdown(report)
    assert "Storage Scanner" in md
    assert str(cfg.paths.videos) in md

    removed = enforce_retention(cfg.paths, max_videos=2, max_storage_gb=6.0)
    assert len(removed) == 1
    assert len(list_video_bundles(cfg.paths)) == 2

    first_id = list_video_bundles(cfg.paths)[0]["id"]
    assert delete_video_bundle(cfg.paths, first_id)
    assert len(list_video_bundles(cfg.paths)) == 1
