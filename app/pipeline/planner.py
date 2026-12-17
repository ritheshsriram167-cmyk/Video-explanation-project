"""Stage 1: Storyboard planner using Pydantic validation and thinking mode."""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.config import AppConfig, REPO_ROOT
from app.llm.client import LLMClient
from app.pipeline.events import EventEmitter, check_cancelled


class ScenePlan(BaseModel):
    """Single storyboard scene specification."""

    scene_index: int = Field(1, ge=0)
    title: str = Field(..., min_length=2, max_length=120)
    narration: str = Field(..., min_length=10, max_length=800)
    visual_elements: list[str] = Field(..., min_length=1, max_length=8)
    animation_beats: list[str] = Field(..., min_length=1, max_length=10)
    target_seconds: float = Field(..., ge=4.0, le=60.0)
    takeaway: str = Field(..., min_length=4, max_length=160)


class Storyboard(BaseModel):
    """Validated 4-to-8 scene explainer video storyboard."""

    title: str = Field(..., min_length=2, max_length=140)
    audience_level: Literal["beginner", "intermediate", "expert"] = "intermediate"
    style: Literal["Midnight", "Chalkboard", "Light"] = "Midnight"
    scenes: list[ScenePlan] = Field(..., min_length=4, max_length=8)

    @field_validator("scenes")
    @classmethod
    def _normalize_indices(cls, scenes: list[ScenePlan]) -> list[ScenePlan]:
        for idx, sc in enumerate(scenes, start=1):
            sc.scene_index = idx
        return scenes


def extract_json_block(raw_text: str) -> str:
    """Extract the outermost JSON object from LLM output, stripping code fences."""
    cleaned = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, re.DOTALL | re.IGNORECASE)
    if fence:
        return fence.group(1).strip()
    start = cleaned.find("{")
    if start == -1:
        return cleaned
    depth = 0
    in_str = False
    escape = False
    for pos in range(start, len(cleaned)):
        ch = cleaned[pos]
        if escape:
            escape = False
            continue
        if ch == "\\" and in_str:
            escape = True
            continue
        if ch == '"':
            in_str = not in_str
            continue
        if not in_str:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return cleaned[start : pos + 1]
    return cleaned[start:]


def _load_prompt(name: str) -> str:
    path: Path = REPO_ROOT / "prompts" / name
    return path.read_text(encoding="utf-8")


def plan_storyboard(
    client: LLMClient,
    config: AppConfig,
    topic: str,
    *,
    target_seconds: int = 60,
    audience_level: str = "intermediate",
    style: str = "Midnight",
    emitter: EventEmitter | None = None,
    cancel_event: threading.Event | None = None,
) -> Storyboard:
    """Generate and Pydantic-validate a 4-8 scene JSON storyboard (thinking enabled)."""
    check_cancelled(cancel_event)
    sys_prompt = _load_prompt("planner.md")
    desired_scenes = 4 if target_seconds <= 45 else (5 if target_seconds <= 75 else (6 if target_seconds <= 130 else 7))
    user_prompt = (
        f"Topic: {topic}\n"
        f"Target total length: {target_seconds} seconds (aim for {desired_scenes} scenes).\n"
        f"Audience level: {audience_level}\n"
        f"Visual style: {style}\n\n"
        "Output ONLY the JSON storyboard object."
    )

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]

    def _on_tok(tok: str) -> None:
        if emitter:
            emitter.emit("Planning", 0.08, "", token_chunk=tok)

    last_error: Exception | None = None
    for attempt in range(2):
        check_cancelled(cancel_event)
        res = client.chat(
            messages,
            enable_thinking=config.planner_enable_thinking,
            reasoning_effort=config.planner_reasoning_effort,
            temperature=config.temperature_planner,
            max_tokens=config.max_tokens_planner,
            stream=True,
            on_token=_on_tok,
            cancel_event=cancel_event,
        )
        json_str = extract_json_block(res.content)
        try:
            parsed = json.loads(json_str)
            # Enforce user-selected style & audience when LLM slightly drifts
            if "style" not in parsed or parsed["style"] not in {"Midnight", "Chalkboard", "Light"}:
                parsed["style"] = style
            if "audience_level" not in parsed or parsed["audience_level"] not in {"beginner", "intermediate", "expert"}:
                parsed["audience_level"] = audience_level
            sb = Storyboard.model_validate(parsed)
            if emitter:
                emitter.emit(
                    "Planning",
                    0.15,
                    f"Planned '{sb.title}' with {len(sb.scenes)} scenes ({res.tokens_per_second:.1f} tok/s).",
                )
            return sb
        except Exception as exc:
            last_error = exc
            if emitter:
                emitter.emit("Planning", 0.10, f"Storyboard JSON validation retry ({exc}).")
            messages.append({"role": "assistant", "content": res.content})
            messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your JSON failed Pydantic validation: {exc}\n"
                        "Return ONLY corrected valid JSON matching the exact schema with 4 to 8 scenes."
                    ),
                }
            )

    raise ValueError(f"Planner failed to produce valid storyboard JSON: {last_error}")


def simplify_scene(
    client: LLMClient,
    config: AppConfig,
    scene: ScenePlan,
    failure_summary: str,
    cancel_event: threading.Event | None = None,
) -> ScenePlan:
    """Simplify a scene plan after repeated Manim render/lint failures."""
    check_cancelled(cancel_event)
    user_prompt = (
        f"Simplify this single storyboard scene (Scene {scene.scene_index}) so it is much easier "
        "and cleaner to animate in ManimCE without LaTeX complexity or crowded elements.\n\n"
        f"Original scene JSON:\n{scene.model_dump_json(indent=2)}\n\n"
        f"Why previous renders failed:\n{failure_summary[:800]}\n\n"
        "Use at most 3 simple visual elements (Text, basic shapes, Arrow, or simple Axes) and return ONLY valid JSON for this single scene."
    )
    res = client.chat(
        [
            {"role": "system", "content": "You simplify Manim storyboard scenes into clean valid JSON objects."},
            {"role": "user", "content": user_prompt},
        ],
        enable_thinking=config.planner_enable_thinking,
        reasoning_effort="low",
        temperature=0.25,
        max_tokens=1024,
        stream=False,
        cancel_event=cancel_event,
    )
    data = json.loads(extract_json_block(res.content))
    data["scene_index"] = scene.scene_index
    return ScenePlan.model_validate(data)
