"""Stage 2: Manim CE scene code writer (non-thinking mode for fast code emission)."""

from __future__ import annotations

import re
import threading
from pathlib import Path

from app.config import AppConfig, REPO_ROOT
from app.llm.client import LLMClient
from app.pipeline.events import EventEmitter, check_cancelled
from app.pipeline.planner import ScenePlan, Storyboard

CODE_FENCE_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(raw_text: str) -> str:
    """Extract Python source from markdown fences or raw assistant response."""
    blocks = CODE_FENCE_RE.findall(raw_text)
    if blocks:
        # Pick the longest python code block
        return max(blocks, key=len).strip() + "\n"
    cleaned = raw_text.strip()
    if "from manim import" in cleaned or "import manim" in cleaned:
        idx = cleaned.find("from manim")
        if idx == -1:
            idx = cleaned.find("import manim")
        return cleaned[idx:].strip() + "\n"
    return cleaned + "\n"


def normalize_scene_class(code: str, scene_index: int) -> str:
    """Ensure the primary Scene subclass is named Scene{scene_index}."""
    expected = f"Scene{scene_index}"
    pattern = re.compile(r"class\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(\s*Scene\s*\)\s*:")
    match = pattern.search(code)
    if match and match.group(1) != expected:
        found = match.group(1)
        code = re.sub(rf"\b{re.escape(found)}\b", expected, code, count=1)
    return code


def _load_few_shot_examples(max_examples: int = 2) -> str:
    ex_dir = REPO_ROOT / "prompts" / "examples"
    if not ex_dir.exists():
        return ""
    snippets: list[str] = []
    for f in sorted(ex_dir.glob("*.py"))[:max_examples]:
        snippets.append(f"### Example ({f.name})\n```python\n{f.read_text(encoding='utf-8').strip()}\n```")
    return "\n\n".join(snippets)


def write_scene_code(
    client: LLMClient,
    config: AppConfig,
    storyboard: Storyboard,
    scene: ScenePlan,
    *,
    emitter: EventEmitter | None = None,
    cancel_event: threading.Event | None = None,
) -> str:
    """Generate Manim CE code for a single storyboard scene (non-thinking mode)."""
    check_cancelled(cancel_event)
    prompt_template = (REPO_ROOT / "prompts" / "writer.md").read_text(encoding="utf-8")
    system_prompt = (
        prompt_template
        .replace("{SCENE_INDEX}", str(scene.scene_index))
        .replace("{STYLE_NAME}", storyboard.style)
    )
    examples_text = _load_few_shot_examples(max_examples=2)

    user_prompt = (
        f"Write a complete Manim Community Edition Python file for Scene {scene.scene_index} "
        f"of the video \"{storyboard.title}\" (Audience: {storyboard.audience_level}, Style: {storyboard.style}).\n\n"
        f"Scene Title: {scene.title}\n"
        f"Narration (for pacing reference): {scene.narration}\n"
        f"Target duration: {scene.target_seconds:.1f} seconds\n"
        f"Visual Elements:\n- " + "\n- ".join(scene.visual_elements) + "\n"
        f"Animation Beats:\n- " + "\n- ".join(scene.animation_beats) + "\n"
        f"Takeaway: {scene.takeaway}\n\n"
        f"Reference quality examples:\n{examples_text}\n\n"
        f"Output ONLY the ```python``` code block defining `class Scene{scene.scene_index}(Scene):`."
    )

    def _on_tok(tok: str) -> None:
        if emitter:
            emitter.emit("Writing", 0.25, "", token_chunk=tok)

    res = client.chat(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        enable_thinking=config.writer_enable_thinking,
        temperature=config.temperature_writer,
        max_tokens=config.max_tokens_writer,
        stream=True,
        on_token=_on_tok,
        cancel_event=cancel_event,
    )
    code = extract_python_code(res.content)
    code = normalize_scene_class(code, scene.scene_index)
    return code
