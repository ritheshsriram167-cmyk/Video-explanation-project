"""Stage 3 + 4 + 5 + 6: Static AST safety check, draft render, layout lint, and iterative fixer."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from pathlib import Path

from app.config import AppConfig, REPO_ROOT
from app.llm.client import LLMClient
from app.pipeline.events import EventEmitter, check_cancelled
from app.pipeline.lint import review_frames_with_vision
from app.pipeline.planner import ScenePlan, Storyboard, simplify_scene
from app.pipeline.render import RenderResult, render_scene_subprocess
from app.pipeline.writer import extract_python_code, normalize_scene_class, write_scene_code
from app.safety import check_manim_code


@dataclass
class SceneBuildResult:
    scene: ScenePlan
    code: str
    draft_render: RenderResult
    attempts_used: int = 1
    warnings_history: list[str] = field(default_factory=list)


def _request_fix(
    client: LLMClient,
    config: AppConfig,
    scene: ScenePlan,
    code: str,
    error_feedback: str,
    emitter: EventEmitter | None,
    cancel_event: threading.Event | None,
) -> str:
    check_cancelled(cancel_event)
    fixer_prompt = (REPO_ROOT / "prompts" / "fixer.md").read_text(encoding="utf-8").replace(
        "{SCENE_INDEX}", str(scene.scene_index)
    )
    user_msg = (
        f"Fix the following Manim scene code for Scene {scene.scene_index} ({scene.title}).\n\n"
        f"Errors / Traceback / Layout Lint Warnings:\n{error_feedback}\n\n"
        f"Current broken code:\n```python\n{code}\n```\n\n"
        f"Return ONLY the full corrected ```python``` file defining `class Scene{scene.scene_index}(Scene):`."
    )

    def _on_tok(tok: str) -> None:
        if emitter:
            emitter.emit("Fixing", 0.45, "", token_chunk=tok)

    res = client.chat(
        [
            {"role": "system", "content": fixer_prompt},
            {"role": "user", "content": user_msg},
        ],
        enable_thinking=config.fixer_enable_thinking,
        temperature=config.temperature_fixer,
        max_tokens=config.max_tokens_fixer,
        stream=True,
        on_token=_on_tok,
        cancel_event=cancel_event,
    )
    fixed = extract_python_code(res.content)
    return normalize_scene_class(fixed, scene.scene_index)


def build_and_verify_scene(
    client: LLMClient,
    config: AppConfig,
    storyboard: Storyboard,
    scene: ScenePlan,
    scratch_dir: Path,
    *,
    max_fix_attempts: int = 4,
    supports_vision: bool = False,
    emitter: EventEmitter | None = None,
    cancel_event: threading.Event | None = None,
) -> SceneBuildResult:
    """Write, AST-check, draft-render, layout-lint, and iteratively repair one scene."""
    current_scene = scene
    code = write_scene_code(
        client,
        config,
        storyboard,
        current_scene,
        emitter=emitter,
        cancel_event=cancel_event,
    )

    simplify_after = int(config.pipeline.get("simplify_after_failures", 2))
    draft_timeout = int(config.pipeline.get("draft_render_timeout_seconds", 120))
    enable_lint = bool(config.pipeline.get("enable_layout_lint", True))

    failures = 0
    history: list[str] = []

    for attempt in range(1, max_fix_attempts + 2):
        check_cancelled(cancel_event)

        # Stage 3: AST safety check
        safety = check_manim_code(code)
        if not safety.ok:
            feedback = "Static AST safety errors:\n" + "\n".join(safety.errors)
            history.append(feedback)
            if emitter:
                emitter.emit("Static check", 0.35, f"Scene {current_scene.scene_index} failed AST check: {safety.errors[0]}")
        else:
            # Stage 4: Draft render + Stage 6: Layout lint
            if emitter:
                emitter.emit("Draft render", 0.40, f"Draft rendering Scene {current_scene.scene_index} (attempt {attempt})...")
            render_res = render_scene_subprocess(
                current_scene.scene_index,
                code,
                scratch_dir,
                quality="480p15",
                timeout_seconds=draft_timeout,
                inject_lint=enable_lint,
                cancel_event=cancel_event,
            )

            if render_res.ok:
                lint_issues = list(render_res.lint_warnings)
                if render_res.video_path and supports_vision:
                    lint_issues.extend(
                        review_frames_with_vision(
                            client,
                            config,
                            render_res.video_path,
                            scratch_dir,
                            supports_vision=supports_vision,
                        )
                    )
                if not lint_issues:
                    return SceneBuildResult(
                        scene=current_scene,
                        code=code,
                        draft_render=render_res,
                        attempts_used=attempt,
                        warnings_history=history,
                    )
                feedback = "Layout lint warnings:\n" + "\n".join(lint_issues)
                history.append(feedback)
                if emitter:
                    emitter.emit("Layout lint", 0.45, f"Scene {current_scene.scene_index} lint: {lint_issues[0]}")
            else:
                feedback = "Manim render traceback (last 40 lines):\n" + render_res.stderr_tail
                history.append(feedback)
                if emitter:
                    emitter.emit("Fixing", 0.45, f"Scene {current_scene.scene_index} draft failed; running fixer ({failures + 1}/{max_fix_attempts}).")

        failures += 1
        if failures > max_fix_attempts:
            break

        # After 2 failures, ask planner to simplify the scene and rewrite fresh
        if failures == simplify_after:
            if emitter:
                emitter.emit("Fixing", 0.48, f"Simplifying Scene {current_scene.scene_index} after {failures} failures...")
            try:
                current_scene = simplify_scene(client, config, current_scene, feedback, cancel_event=cancel_event)
                code = write_scene_code(
                    client,
                    config,
                    storyboard,
                    current_scene,
                    emitter=emitter,
                    cancel_event=cancel_event,
                )
                continue
            except Exception:
                pass

        code = _request_fix(
            client,
            config,
            current_scene,
            code,
            feedback,
            emitter=emitter,
            cancel_event=cancel_event,
        )

    # Final fallback: if AST passed and draft rendered with minor lint warnings, return best effort
    final_safety = check_manim_code(code)
    if final_safety.ok:
        last_try = render_scene_subprocess(
            current_scene.scene_index,
            code,
            scratch_dir,
            quality="480p15",
            timeout_seconds=draft_timeout,
            inject_lint=False,
            cancel_event=cancel_event,
        )
        if last_try.ok:
            return SceneBuildResult(
                scene=current_scene,
                code=code,
                draft_render=last_try,
                attempts_used=max_fix_attempts + 1,
                warnings_history=history,
            )

    raise RuntimeError(
        f"Scene {current_scene.scene_index} could not pass verification after {max_fix_attempts} fix attempts.\n"
        + (history[-1] if history else "")
    )
