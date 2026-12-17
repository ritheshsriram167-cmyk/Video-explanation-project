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
    create_library_zip,
    delete_video_bundle,
    enforce_retention,
    format_resource_scan_markdown,
    format_temp_space_markdown,
    list_unfinished_projects,
    list_video_bundles,
    load_project_bundle,
    load_project_checkpoint,
    record_video_download,
    resolve_video_bundle_id,
    save_project_checkpoint,
    scan_runtime_resources,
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
    assert all(b["generated"] and not b["downloaded"] for b in bundles)

    # Create simulated downloaded assets in tools & record individual + ZIP downloads
    (cfg.paths.tools / "kokoro").mkdir(parents=True, exist_ok=True)
    (cfg.paths.tools / "kokoro" / "kokoro-v1.0.onnx").write_bytes(b"onnx")
    (cfg.paths.tools / "cloudflared").write_bytes(b"cfbin")

    first_id_before = bundles[0]["id"]
    assert resolve_video_bundle_id(cfg.paths, str(cfg.paths.videos / first_id_before / "final.mp4")) == first_id_before
    assert resolve_video_bundle_id(cfg.paths, "../outside") == ""
    assert record_video_download(cfg.paths, first_id_before, via="direct_mp4")

    report = scan_temp_space(cfg.paths)
    assert report.videos_count == 3
    assert report.downloaded_videos_count == 1
    assert report.pending_videos_count == 2
    assert any("kokoro-v1.0.onnx" in item for item in report.downloaded_tools)
    assert any("cloudflared" in item for item in report.downloaded_tools)

    zip_path = create_library_zip(cfg.paths)
    assert zip_path is not None and zip_path.exists()
    report_after_zip = scan_temp_space(cfg.paths)
    assert report_after_zip.downloaded_videos_count == 3
    assert len(report_after_zip.zip_exports) == 1
    md = format_temp_space_markdown(report_after_zip)
    assert "Storage & Downloads Scanner" in md
    assert "Exported Library ZIP Downloads" in md
    assert str(cfg.paths.videos) in md

    removed = enforce_retention(cfg.paths, max_videos=2, max_storage_gb=6.0)
    assert len(removed) == 1
    assert len(list_video_bundles(cfg.paths)) == 2

    first_id = list_video_bundles(cfg.paths)[0]["id"]
    assert delete_video_bundle(cfg.paths, first_id)
    assert len(list_video_bundles(cfg.paths)) == 1

    # Verify unfinished project checkpoint scanner + resource scanner
    pend_id, pend_dir, _ = create_job_dirs(cfg.paths, "Unfinished Optics Topic")
    (pend_dir / "prompt.txt").write_text("Explain lens refraction", encoding="utf-8")
    (pend_dir / "storyboard.json").write_text(
        json.dumps({"title": "Lens Refraction", "scenes": [_sample_scene(1), _sample_scene(2), _sample_scene(3), _sample_scene(4)]}),
        encoding="utf-8",
    )
    (pend_dir / "scenes" / "scene_01.py").write_text("from manim import *\nclass Scene1(Scene):\n    def construct(self):\n        pass\n", encoding="utf-8")
    save_project_checkpoint(
        pend_dir,
        {
            "job_id": pend_id,
            "prompt": "Explain lens refraction",
            "status": "stopped",
            "stage": "Writing",
            "progress": 0.35,
            "completed_steps": {"storyboard": True, "verified_scenes": [1]},
        },
    )
    loaded_ckpt = load_project_checkpoint(pend_dir)
    assert loaded_ckpt and loaded_ckpt["status"] == "stopped"
    unfinished = list_unfinished_projects(cfg.paths)
    assert len(unfinished) == 1
    assert unfinished[0]["id"] == pend_id
    assert unfinished[0]["verified_scenes"] == [1]
    assert unfinished[0]["total_scenes"] == 4

    bundle = load_project_bundle(cfg.paths, pend_id)
    assert bundle and bundle["completed"] is False and 1 in bundle["scene_codes"]

    res = scan_runtime_resources(cfg.paths, llm_port=18999, mock_llm=True)
    assert res["completed_count"] == 1
    assert res["unfinished_count"] == 1
    res_md = format_resource_scan_markdown(res)
    assert "Environment & Resume Resource Scan" in res_md
