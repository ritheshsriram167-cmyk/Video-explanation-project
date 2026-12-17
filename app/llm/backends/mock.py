"""Mock OpenAI-compatible HTTP server for GPU-free testing of the entire pipeline & UI."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from app.config import AppConfig
from app.llm.backends.base import LLMBackend

logger = logging.getLogger("explainer.llm.mock")


def _extract_scene_number(prompt: str) -> int:
    m = re.search(r"scene\s+(\d+)", prompt, re.IGNORECASE)
    return int(m.group(1)) if m else 1


def _extract_topic(prompt: str) -> str:
    m = re.search(r"Topic:\s*(.+)", prompt)
    if m:
        return m.group(1).strip().strip('"')
    m2 = re.search(r"User question/topic:\s*(.+)", prompt)
    if m2:
        return m2.group(1).strip().strip('"')
    return "How Gradient Descent Works"


def _mock_storyboard_json(prompt: str) -> str:
    topic = _extract_topic(prompt)
    clean_title = topic[:60].rstrip("?.!") or "Visual Concept Explainer"
    storyboard = {
        "title": clean_title,
        "audience_level": "intermediate",
        "style": "Midnight",
        "scenes": [
            {
                "scene_index": 1,
                "title": "The Core Question",
                "narration": f"Let us explore {clean_title} visually. Every complex idea starts with one intuitive picture.",
                "visual_elements": [
                    "Large section header text",
                    "Central highlighted concept card",
                    "Labeled input node and target arrow",
                ],
                "animation_beats": [
                    "Write the scene heading at top",
                    "Fade in the core concept box",
                    "Indicate key relationship arrow",
                ],
                "target_seconds": 8.0,
                "takeaway": f"Core idea: {clean_title} connects inputs to outcomes.",
            },
            {
                "scene_index": 2,
                "title": "Building the Mechanism",
                "narration": "Notice how each step transforms the state cleanly. Watching the geometry makes the rule memorable.",
                "visual_elements": [
                    "Step-by-step equation MathTex",
                    "Two color-coded geometric blocks",
                    "Transform arrow connecting states",
                ],
                "animation_beats": [
                    "Create left and right state boxes",
                    "Write key formula below",
                    "Transform highlight to show change",
                ],
                "target_seconds": 9.0,
                "takeaway": "Small local updates add up to global structure.",
            },
            {
                "scene_index": 3,
                "title": "Testing an Example",
                "narration": "Let us plug in concrete numbers to see the rule in action. Every term matches our diagram.",
                "visual_elements": [
                    "Numbered axes or bar comparison",
                    "SurroundingRectangle around result",
                    "Step label callout",
                ],
                "animation_beats": [
                    "Draw coordinate frame safely inside margins",
                    "Animate dot moving toward optimum",
                    "Circumscribe the resulting value",
                ],
                "target_seconds": 9.0,
                "takeaway": "Concrete examples verify the intuition immediately.",
            },
            {
                "scene_index": 4,
                "title": "Key Takeaway",
                "narration": f"To wrap up {clean_title}, remember the visual pattern: simple rules repeated reliably produce deep insight.",
                "visual_elements": [
                    "Three concise summary bullets",
                    "Final highlighted takeaway banner",
                ],
                "animation_beats": [
                    "Fade in three ordered summary lines",
                    "Highlight the closing takeaway",
                ],
                "target_seconds": 8.0,
                "takeaway": f"Summary: {clean_title} relies on clear iterative structure.",
            },
        ],
    }
    return json.dumps(storyboard, indent=2)


def _mock_simplify_scene_json(prompt: str) -> str:
    idx = _extract_scene_number(prompt)
    simplified = {
        "scene_index": idx,
        "title": f"Simplified Step {idx}",
        "narration": "Let us focus on the cleanest geometric view of this step so every element stays crystal clear.",
        "visual_elements": [
            "Title text",
            "Two simple labeled rectangles",
            "One clear connecting arrow",
        ],
        "animation_beats": [
            "Write title",
            "Fade in two rectangles side by side",
            "Create connecting arrow and takeaway",
        ],
        "target_seconds": 8.0,
        "takeaway": "Simple structure makes each transition effortless to follow.",
    }
    return json.dumps(simplified, indent=2)


def _mock_scene_code(scene_idx: int, prompt: str) -> str:
    title_match = re.search(r"Scene Title:\s*(.+)", prompt)
    scene_title = (title_match.group(1).strip() if title_match else f"Step {scene_idx}")[:42]
    safe_title = scene_title.replace('"', "'")

    takeaway_match = re.search(r"Takeaway:\s*(.+)", prompt)
    takeaway = (takeaway_match.group(1).strip() if takeaway_match else "Key intuition unlocked.")[:68]
    safe_takeaway = takeaway.replace('"', "'")

    if scene_idx == 1:
        body = f'''from manim import *


class Scene1(Scene):
    def construct(self):
        self.camera.background_color = "#0B0F1A"

        heading = Text("{safe_title}", font_size=48, color=WHITE).to_edge(UP, buff=0.65)
        input_box = RoundedRectangle(corner_radius=0.2, width=3.2, height=1.6, color="#3B82F6", stroke_width=4)
        input_lbl = Text("Input State", font_size=32, color="#93C5FD").move_to(input_box)
        left_group = VGroup(input_box, input_lbl)

        output_box = RoundedRectangle(corner_radius=0.2, width=3.2, height=1.6, color="#10B981", stroke_width=4)
        output_lbl = Text("Insight", font_size=32, color="#6EE7B7").move_to(output_box)
        right_group = VGroup(output_box, output_lbl)

        arrow = Arrow(LEFT * 0.8, RIGHT * 0.8, color="#FACC15", stroke_width=5)
        diagram = VGroup(left_group, arrow, right_group).arrange(RIGHT, buff=0.5).move_to(ORIGIN + UP * 0.2)

        takeaway = Text("{safe_takeaway}", font_size=32, color="#FACC15").to_edge(DOWN, buff=0.65)

        self.play(Write(heading), run_time=1.0)
        self.play(FadeIn(left_group, shift=RIGHT * 0.2), run_time=0.9)
        self.play(Create(arrow), FadeIn(right_group, shift=RIGHT * 0.2), run_time=1.1)
        self.play(Indicate(right_group, color="#FACC15"), run_time=0.9)
        self.play(Write(takeaway), run_time=1.0)
        self.wait(2.5)
'''
    elif scene_idx == 2:
        body = f'''from manim import *


class Scene2(Scene):
    def construct(self):
        self.camera.background_color = "#0B0F1A"

        heading = Text("{safe_title}", font_size=48, color=WHITE).to_edge(UP, buff=0.65)
        box_a = Square(side_length=2.1, color="#3B82F6", stroke_width=4)
        lbl_a = Text("Before", font_size=32, color=WHITE).move_to(box_a)
        grp_a = VGroup(box_a, lbl_a)

        box_b = Circle(radius=1.1, color="#FACC15", stroke_width=4)
        lbl_b = Text("After", font_size=32, color="#FACC15").move_to(box_b)
        grp_b = VGroup(box_b, lbl_b)

        rule_txt = Text("Step-by-step update rule", font_size=34, color="#6EE7B7")
        stack = VGroup(grp_a, rule_txt).arrange(DOWN, buff=0.6).move_to(ORIGIN + UP * 0.2)
        grp_b.move_to(grp_a.get_center())

        takeaway = Text("{safe_takeaway}", font_size=32, color="#10B981").to_edge(DOWN, buff=0.65)

        self.play(Write(heading), run_time=1.0)
        self.play(Create(box_a), FadeIn(lbl_a), run_time=1.0)
        self.play(Write(rule_txt), run_time=0.9)
        self.play(ReplacementTransform(grp_a, grp_b), run_time=1.2)
        self.play(Circumscribe(grp_b, color="#10B981"), run_time=0.9)
        self.play(Write(takeaway), run_time=1.0)
        self.wait(2.5)
'''
    elif scene_idx == 3:
        body = f'''from manim import *


class Scene3(Scene):
    def construct(self):
        self.camera.background_color = "#0B0F1A"

        heading = Text("{safe_title}", font_size=48, color=WHITE).to_edge(UP, buff=0.65)
        axes = Axes(
            x_range=[-3, 3, 1],
            y_range=[0, 5, 1],
            x_length=7.0,
            y_length=3.5,
            axis_config={{"color": "#94A3B8", "stroke_width": 3}},
        ).move_to(ORIGIN + UP * 0.15)
        curve = axes.plot(lambda x: 0.45 * x * x + 0.4, color="#3B82F6", stroke_width=5)
        dot = Dot(axes.c2p(-2.2, 0.45 * 4.84 + 0.4), color="#FACC15", radius=0.14)
        min_dot = Dot(axes.c2p(0.0, 0.4), color="#10B981", radius=0.14)
        badge = SurroundingRectangle(min_dot, color="#10B981", buff=0.18, stroke_width=4)

        takeaway = Text("{safe_takeaway}", font_size=32, color="#FACC15").to_edge(DOWN, buff=0.65)

        self.play(Write(heading), run_time=1.0)
        self.play(Create(axes), Create(curve), run_time=1.4)
        self.play(FadeIn(dot), run_time=0.7)
        self.play(dot.animate.move_to(min_dot.get_center()), run_time=1.4)
        self.play(Create(badge), run_time=0.8)
        self.play(Write(takeaway), run_time=1.0)
        self.wait(2.5)
'''
    else:
        cls_name = f"Scene{scene_idx}"
        body = f'''from manim import *


class {cls_name}(Scene):
    def construct(self):
        self.camera.background_color = "#0B0F1A"

        heading = Text("{safe_title}", font_size=48, color=WHITE).to_edge(UP, buff=0.65)
        line1 = Text("1. Start from a clear visual model", font_size=34, color="#93C5FD")
        line2 = Text("2. Apply small step-by-step updates", font_size=34, color="#FACC15")
        line3 = Text("3. Verify with concrete intuition", font_size=34, color="#6EE7B7")
        bullets = VGroup(line1, line2, line3).arrange(DOWN, aligned_edge=LEFT, buff=0.45).move_to(ORIGIN + UP * 0.2)
        frame = SurroundingRectangle(bullets, color="#3B82F6", buff=0.35, stroke_width=3)

        takeaway = Text("{safe_takeaway}", font_size=32, color="#10B981").to_edge(DOWN, buff=0.65)

        self.play(Write(heading), run_time=1.0)
        self.play(FadeIn(line1, shift=RIGHT * 0.2), run_time=0.8)
        self.play(FadeIn(line2, shift=RIGHT * 0.2), run_time=0.8)
        self.play(FadeIn(line3, shift=RIGHT * 0.2), run_time=0.8)
        self.play(Create(frame), run_time=0.8)
        self.play(Write(takeaway), run_time=1.0)
        self.wait(2.5)
'''
    return f"```python\n{body}\n```"


def generate_mock_response(messages: list[dict[str, Any]]) -> str:
    """Produce deterministic, valid responses for every pipeline stage."""
    joined = "\n".join(str(m.get("content", "")) for m in messages)
    lower = joined.lower()

    if "explain why 2 + 2 = 4" in lower:
        return "Two pairs of two objects combine into four objects total."
    if "simplify this single storyboard scene" in lower or "simplify scene" in lower:
        return _mock_simplify_scene_json(joined)
    if "storyboard" in lower and "scenes" in lower and "json" in lower:
        return _mock_storyboard_json(joined)
    if "fix the following manim" in lower or "traceback" in lower or "layout lint" in lower:
        idx = _extract_scene_number(joined)
        return _mock_scene_code(idx, joined)
    if "write a complete manim" in lower or "class scene" in lower:
        idx = _extract_scene_number(joined)
        return _mock_scene_code(idx, joined)
    return "OK"


class MockLLMBackend(LLMBackend):
    """In-process ThreadingHTTPServer speaking OpenAI /v1/chat/completions."""

    name = "mock"
    supports_vision = True

    def __init__(self, config: AppConfig) -> None:
        super().__init__()
        self.config = config
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        model_id = self.config.model_id

        class _Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                if self.path == "/health":
                    self._send_json(200, {"status": "ok", "mode": "mock"})
                elif self.path == "/v1/models":
                    self._send_json(
                        200,
                        {
                            "object": "list",
                            "data": [{"id": model_id, "object": "model", "owned_by": "mock"}],
                        },
                    )
                else:
                    self._send_json(404, {"error": "not found"})

            def do_POST(self) -> None:
                if self.path != "/v1/chat/completions":
                    self._send_json(404, {"error": "not found"})
                    return
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                body = json.loads(raw.decode("utf-8"))
                messages = body.get("messages", [])
                stream = bool(body.get("stream", False))
                reply = generate_mock_response(messages)

                if not stream:
                    self._send_json(
                        200,
                        {
                            "id": f"chatcmpl-mock-{uuid.uuid4().hex[:8]}",
                            "object": "chat.completion",
                            "created": int(time.time()),
                            "model": model_id,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {"role": "assistant", "content": reply},
                                    "finish_reason": "stop",
                                }
                            ],
                            "usage": {"completion_tokens": max(1, len(reply.split()))},
                        },
                    )
                    return

                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                cid = f"chatcmpl-mock-{uuid.uuid4().hex[:8]}"
                words = re.findall(r"\S+\s*", reply) or [reply]
                for w in words:
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": int(time.time()),
                        "model": model_id,
                        "choices": [{"index": 0, "delta": {"content": w}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                    self.wfile.flush()
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()

            def _send_json(self, code: int, data: dict[str, Any]) -> None:
                payload = json.dumps(data).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self._server = ThreadingHTTPServer(("127.0.0.1", self.config.llm_port), _Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        self.served_model_id = model_id
        self.details = f"Mock-LLM local OpenAI server | model={model_id}"
        logger.info("Mock LLM server listening on port %s", self.config.llm_port)

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server.server_close()
            self._server = None
        self._thread = None

    def is_alive(self) -> bool:
        return self._server is not None
