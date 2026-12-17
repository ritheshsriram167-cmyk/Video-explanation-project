"""Stage 6: Layout lint injector (frame margins + text overlap) and optional 3-frame VLM review."""

from __future__ import annotations

import base64
import json
import subprocess
from pathlib import Path
from typing import Any

from app.config import AppConfig
from app.llm.client import LLMClient

LINT_HARNESS_TEMPLATE = '''

# --- Injected Trusted Layout Lint Wrapper ---
import json as _lint_json
from pathlib import Path as _LintPath
from manim import Text as _LintText, MathTex as _LintMathTex, Tex as _LintTex, config as _lint_cfg

class Lint{CLASS_NAME}({CLASS_NAME}):
    def _lint_collect_warnings(self):
        warnings = getattr(self, "_lint_warnings", [])
        seen = getattr(self, "_lint_seen", set())
        fw = float(_lint_cfg.frame_width) / 2.0 - 0.5
        fh = float(_lint_cfg.frame_height) / 2.0 - 0.5

        def _bounds(m):
            try:
                pts = m.get_all_points()
                if pts is None or len(pts) == 0:
                    return None
                return (
                    float(m.get_left()[0]),
                    float(m.get_bottom()[1]),
                    float(m.get_right()[0]),
                    float(m.get_top()[1]),
                )
            except Exception:
                return None

        text_boxes = []
        for mob in list(self.mobjects):
            b = _bounds(mob)
            if b is None:
                continue
            x0, y0, x1, y1 = b
            if x0 < -fw or x1 > fw or y0 < -fh or y1 > fh:
                msg = f"Layout warning: Mobject {{type(mob).__name__}} exceeds 0.5-unit safe frame margin (x=[{{x0:.2f}}, {{x1:.2f}}] limit +-{{fw:.2f}}, y=[{{y0:.2f}}, {{y1:.2f}}] limit +-{{fh:.2f}})."
                if msg not in seen:
                    seen.add(msg)
                    warnings.append(msg)

            # Collect leaf Text/MathTex/Tex items for pairwise overlap check
            stack = [mob]
            while stack:
                cur = stack.pop()
                if isinstance(cur, (_LintText, _LintMathTex, _LintTex)):
                    tb = _bounds(cur)
                    if tb is not None and (tb[2] - tb[0]) > 0.05 and (tb[3] - tb[1]) > 0.05:
                        label = getattr(cur, "original_text", None) or getattr(cur, "tex_string", None) or type(cur).__name__
                        text_boxes.append((id(cur), str(label)[:40], tb))
                elif hasattr(cur, "submobjects") and cur.submobjects:
                    stack.extend(cur.submobjects)

        for i in range(len(text_boxes)):
            id1, lbl1, (ax0, ay0, ax1, ay1) = text_boxes[i]
            area1 = max(1e-6, (ax1 - ax0) * (ay1 - ay0))
            for j in range(i + 1, len(text_boxes)):
                id2, lbl2, (bx0, by0, bx1, by1) = text_boxes[j]
                if id1 == id2:
                    continue
                ix0, iy0 = max(ax0, bx0), max(ay0, by0)
                ix1, iy1 = min(ax1, bx1), min(ay1, by1)
                if ix1 > ix0 and iy1 > iy0:
                    inter = (ix1 - ix0) * (iy1 - iy0)
                    area2 = max(1e-6, (bx1 - bx0) * (by1 - by0))
                    ratio = inter / min(area1, area2)
                    if ratio > 0.08:
                        msg = f"Layout warning: Text '{{lbl1}}' overlaps '{{lbl2}}' by {{ratio*100:.0f}}%. Separate with arrange/next_to."
                        if msg not in seen:
                            seen.add(msg)
                            warnings.append(msg)

        self._lint_warnings = warnings
        self._lint_seen = seen

    def play(self, *args, **kwargs):
        res = super().play(*args, **kwargs)
        self._lint_collect_warnings()
        return res

    def wait(self, *args, **kwargs):
        self._lint_collect_warnings()
        return super().wait(*args, **kwargs)

    def tear_down(self):
        self._lint_collect_warnings()
        _LintPath("{LINT_OUT}").write_text(
            _lint_json.dumps(getattr(self, "_lint_warnings", []), indent=2),
            encoding="utf-8",
        )
        super().tear_down()
'''


def build_lint_wrapped_source(scene_code: str, class_name: str, lint_out_path: Path) -> tuple[str, str]:
    """Return (wrapped_source_code, target_class_name) for draft render + layout lint."""
    wrapped = scene_code.rstrip() + LINT_HARNESS_TEMPLATE.format(
        CLASS_NAME=class_name,
        LINT_OUT=str(lint_out_path).replace("\\", "/"),
    )
    return wrapped, f"Lint{class_name}"


def read_lint_warnings(lint_out_path: Path) -> list[str]:
    """Load layout lint warnings emitted during draft render."""
    if not lint_out_path.exists():
        return []
    try:
        data = json.loads(lint_out_path.read_text(encoding="utf-8"))
        return [str(x) for x in data if x]
    except Exception:
        return []


def sample_frames_for_vision(video_path: Path, scratch_dir: Path, num_frames: int = 3) -> list[Path]:
    """Extract evenly spaced PNG frames from a draft MP4 using ffmpeg."""
    if not video_path.exists():
        return []
    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        timeout=15,
        check=False,
    )
    try:
        duration = max(1.0, float(probe.stdout.strip()))
    except ValueError:
        duration = 6.0

    frames: list[Path] = []
    for i in range(num_frames):
        frac = (i + 1) / (num_frames + 1)
        ts = duration * frac
        out_png = scratch_dir / f"{video_path.stem}_frame_{i + 1}.png"
        res = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-ss",
                f"{ts:.2f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-q:v",
                "3",
                str(out_png),
            ],
            capture_output=True,
            timeout=20,
            check=False,
        )
        if res.returncode == 0 and out_png.exists():
            frames.append(out_png)
    return frames


def review_frames_with_vision(
    client: LLMClient,
    config: AppConfig,
    video_path: Path,
    scratch_dir: Path,
    supports_vision: bool,
) -> list[str]:
    """Optionally review 3 sampled frames via multimodal VLM; skip if unavailable."""
    if not config.pipeline.get("enable_vision_review", False) or not supports_vision:
        return []

    n_frames = int(config.pipeline.get("vision_sample_frames", 3))
    frame_paths = sample_frames_for_vision(video_path, scratch_dir, num_frames=n_frames)
    if not frame_paths:
        return []

    content: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                "Inspect these 3 frames from a Manim educational animation. "
                "Report ONLY genuine layout defects: clipped text, overlapping text, illegible tiny text, or empty blank frames. "
                'Respond with JSON: {"ok": true, "issues": []}'
            ),
        }
    ]
    for fp in frame_paths:
        b64 = base64.b64encode(fp.read_bytes()).decode("ascii")
        content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})

    try:
        res = client.chat(
            [{"role": "user", "content": content}],
            enable_thinking=False,
            temperature=0.1,
            max_tokens=400,
            stream=False,
        )
        data = json.loads(res.content[res.content.find("{") : res.content.rfind("}") + 1])
        if not data.get("ok", True):
            return [f"Vision review warning: {i}" for i in data.get("issues", [])]
    except Exception:
        return []
    return []
