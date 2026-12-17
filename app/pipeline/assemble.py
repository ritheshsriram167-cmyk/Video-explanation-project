"""Stage 9 & 10: Title card, scene concat, audio mux, optional subtitles, thumbnail, manifest."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from app.pipeline.planner import Storyboard
from app.pipeline.render import probe_media_duration

QUALITY_DIMS = {
    "480p15": (854, 480, 15),
    "draft": (854, 480, 15),
    "720p30": (1280, 720, 30),
    "1080p30": (1920, 1080, 30),
}

STYLE_COLORS = {
    "Midnight": ("#0B0F1A", "#F8FAFC", "#3B82F6", "#FACC15"),
    "Chalkboard": ("#112218", "#F1F5F9", "#38BDF8", "#FDE047"),
    "Light": ("#F8FAFC", "#0F172A", "#2563EB", "#D97706"),
}


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                pass
    return ImageFont.load_default()


def create_title_card_clip(
    title: str,
    subtitle: str,
    style: str,
    quality: str,
    out_mp4: Path,
    duration_seconds: float = 2.4,
) -> float:
    """Render a crisp title card video clip with silence using Pillow + ffmpeg."""
    width, height, fps = QUALITY_DIMS.get(quality, (1280, 720, 30))
    bg, fg, accent, highlight = STYLE_COLORS.get(style, STYLE_COLORS["Midnight"])

    img = Image.new("RGB", (width, height), color=bg)
    draw = ImageDraw.Draw(img)
    pad = int(min(width, height) * 0.06)
    draw.rounded_rectangle(
        [pad, pad, width - pad, height - pad],
        radius=24,
        outline=accent,
        width=4,
    )

    title_font = _load_font(max(28, int(height * 0.068)))
    sub_font = _load_font(max(18, int(height * 0.036)))

    # Word-wrap title nicely
    words = title.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = f"{cur} {w}".strip()
        bbox = draw.textbbox((0, 0), test, font=title_font)
        if bbox[2] - bbox[0] > width * 0.78 and cur:
            lines.append(cur)
            cur = w
        else:
            cur = test
    if cur:
        lines.append(cur)

    total_h = len(lines) * int(height * 0.095)
    y = int(height * 0.42 - total_h / 2)
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=title_font)
        tw = bbox[2] - bbox[0]
        draw.text(((width - tw) / 2, y), line, fill=fg, font=title_font)
        y += int(height * 0.095)

    sub_bbox = draw.textbbox((0, 0), subtitle, font=sub_font)
    sw = sub_bbox[2] - sub_bbox[0]
    draw.text(((width - sw) / 2, y + int(height * 0.04)), subtitle, fill=highlight, font=sub_font)

    png_path = out_mp4.with_suffix(".png")
    img.save(png_path)

    cmd = [
        "ffmpeg",
        "-y",
        "-loop",
        "1",
        "-i",
        str(png_path),
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=44100:cl=mono",
        "-t",
        f"{duration_seconds:.2f}",
        "-vf",
        f"fps={fps},format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=True)
    return probe_media_duration(out_mp4) or duration_seconds


def _mux_scene_av(
    scene_mp4: Path,
    audio_wav: Path,
    out_mp4: Path,
    quality: str,
) -> float:
    """Normalize scene video resolution/fps and mux synchronized narration audio."""
    width, height, fps = QUALITY_DIMS.get(quality, (1280, 720, 30))
    vid_dur = probe_media_duration(scene_mp4)
    aud_dur = probe_media_duration(audio_wav)

    # If audio runs slightly longer than rendered video, clone last frame cleanly
    extra_clone = max(0.0, aud_dur - vid_dur)
    vf_parts = [
        f"scale={width}:{height}:force_original_aspect_ratio=decrease",
        f"pad={width}:{height}:(ow-iw)/2:(oh-ih)/2",
        f"fps={fps}",
        "format=yuv420p",
    ]
    if extra_clone > 0.05:
        vf_parts.append(f"tpad=stop_mode=clone:stop_duration={extra_clone:.3f}")

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(scene_mp4),
        "-i",
        str(audio_wav),
        "-vf",
        ",".join(vf_parts),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-c:a",
        "aac",
        "-ar",
        "44100",
        "-ac",
        "1",
        "-shortest",
        str(out_mp4),
    ]
    subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=True)
    return probe_media_duration(out_mp4)


def _format_srt_ts(seconds: float) -> str:
    ms = int(round(max(0.0, seconds) * 1000))
    h = ms // 3600000
    ms %= 3600000
    m = ms // 60000
    ms %= 60000
    s = ms // 1000
    ms %= 1000
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt_file(
    entries: list[tuple[float, float, str]],
    srt_path: Path,
) -> None:
    lines: list[str] = []
    for idx, (start_s, end_s, text) in enumerate(entries, start=1):
        lines.append(str(idx))
        lines.append(f"{_format_srt_ts(start_s)} --> {_format_srt_ts(end_s)}")
        lines.append(text.strip())
        lines.append("")
    srt_path.write_text("\n".join(lines), encoding="utf-8")


def assemble_final_video(
    storyboard: Storyboard,
    prompt: str,
    scene_videos: dict[int, Path],
    scene_audios: dict[int, Path],
    output_dir: Path,
    scratch_dir: Path,
    *,
    quality: str = "720p30",
    burn_subtitles: bool = True,
    backend_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assemble title card + scenes + narration + subtitles + thumbnail + manifest."""
    clips: list[Path] = []
    srt_entries: list[tuple[float, float, str]] = []

    title_clip = scratch_dir / "00_title_card.mp4"
    cursor_s = create_title_card_clip(
        storyboard.title,
        f"Style: {storyboard.style} | Level: {storyboard.audience_level}",
        storyboard.style,
        quality,
        title_clip,
    )
    clips.append(title_clip)

    for sc in storyboard.scenes:
        idx = sc.scene_index
        muxed = scratch_dir / f"muxed_scene_{idx:02d}.mp4"
        dur = _mux_scene_av(scene_videos[idx], scene_audios[idx], muxed, quality)
        srt_entries.append((cursor_s + 0.1, cursor_s + max(0.5, dur - 0.1), sc.narration))
        cursor_s += dur
        clips.append(muxed)

    concat_list = scratch_dir / "concat_list.txt"
    concat_list.write_text(
        "\n".join(f"file '{str(c).replace(chr(39), chr(39) + chr(92) + chr(39) + chr(39))}'" for c in clips),
        encoding="utf-8",
    )

    raw_concat = scratch_dir / "concat_raw.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(concat_list),
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-c:a",
            "aac",
            "-movflags",
            "+faststart",
            str(raw_concat),
        ],
        capture_output=True,
        text=True,
        timeout=180,
        check=True,
    )

    srt_path = output_dir / "subtitles.srt"
    write_srt_file(srt_entries, srt_path)

    final_mp4 = output_dir / "final.mp4"
    subtitled_ok = False
    if burn_subtitles and srt_entries:
        escaped_srt = str(srt_path).replace("\\", "/").replace(":", "\\:")
        sub_cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(raw_concat),
            "-vf",
            f"subtitles='{escaped_srt}':force_style='FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,Outline=2'",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(final_mp4),
        ]
        proc = subprocess.run(sub_cmd, capture_output=True, text=True, timeout=180, check=False)
        subtitled_ok = proc.returncode == 0 and final_mp4.exists()

    if not subtitled_ok:
        final_mp4.write_bytes(raw_concat.read_bytes())

    total_duration = probe_media_duration(final_mp4)
    thumb_path = output_dir / "thumbnail.jpg"
    thumb_ts = max(1.0, total_duration * 0.35)
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-ss",
            f"{thumb_ts:.2f}",
            "-i",
            str(final_mp4),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(thumb_path),
        ],
        capture_output=True,
        timeout=20,
        check=False,
    )

    (output_dir / "prompt.txt").write_text(prompt, encoding="utf-8")
    (output_dir / "storyboard.json").write_text(storyboard.model_dump_json(indent=2), encoding="utf-8")

    manifest: dict[str, Any] = {
        "title": storyboard.title,
        "prompt": prompt,
        "audience_level": storyboard.audience_level,
        "style": storyboard.style,
        "quality": quality,
        "duration_seconds": round(total_duration, 2),
        "scenes_count": len(storyboard.scenes),
        "subtitles_burned": subtitled_ok,
        "output_dir": str(output_dir),
        "final_video": str(final_mp4),
        "thumbnail": str(thumb_path) if thumb_path.exists() else None,
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "backend": backend_info or {},
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
