"""Stage 7: CPU-only TTS narration (Kokoro ONNX) and scene pacing / ffmpeg atempo sync."""

from __future__ import annotations

import logging
import re
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

import httpx
import numpy as np

from app.config import AppConfig

logger = logging.getLogger("explainer.pipeline.narrate")


@dataclass
class SceneAudioResult:
    scene_index: int
    wav_path: Path
    duration_seconds: float
    used_tts: bool


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with httpx.Client(timeout=120.0, follow_redirects=True) as client:
        with client.stream("GET", url) as resp:
            resp.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                    fh.write(chunk)
    tmp.replace(dest)


def ensure_kokoro_assets(config: AppConfig) -> tuple[Path, Path]:
    """Download kokoro-v1.0.onnx and voices-v1.0.bin into temp tools/kokoro/ if absent."""
    kokoro_dir = config.paths.tools / "kokoro"
    model_path = kokoro_dir / "kokoro-v1.0.onnx"
    voices_path = kokoro_dir / "voices-v1.0.bin"

    if not model_path.exists() or model_path.stat().st_size < 1_000_000:
        _download_file(str(config.tts["kokoro_model_url"]), model_path)
    if not voices_path.exists() or voices_path.stat().st_size < 100_000:
        _download_file(str(config.tts["kokoro_voices_url"]), voices_path)
    return model_path, voices_path


def write_silence_wav(path: Path, seconds: float, sample_rate: int = 24000) -> float:
    """Write a valid silent mono PCM16 WAV file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    dur = max(0.5, float(seconds))
    n_samples = int(dur * sample_rate)
    silence = np.zeros(n_samples, dtype=np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(silence.tobytes())
    return dur


def measure_wav_duration(path: Path) -> float:
    with wave.open(str(path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
        return frames / float(rate or 24000)


class NarratorEngine:
    """Lazy-loading CPU Kokoro-ONNX narrator with clean silent fallback."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._kokoro = None
        self._init_error: str | None = None

    def _get_kokoro(self):
        if self._kokoro is not None:
            return self._kokoro
        if self._init_error is not None:
            return None
        try:
            from kokoro_onnx import Kokoro

            model_path, voices_path = ensure_kokoro_assets(self.config)
            self._kokoro = Kokoro(str(model_path), str(voices_path))
            return self._kokoro
        except Exception as exc:
            self._init_error = str(exc)
            logger.warning("Kokoro-ONNX unavailable (%s); falling back to silent timed tracks.", exc)
            return None

    def synthesize_scene(
        self,
        scene_index: int,
        text: str,
        out_wav: Path,
        *,
        enabled: bool = True,
        voice: str = "af_heart",
        fallback_seconds: float = 8.0,
    ) -> SceneAudioResult:
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        if not enabled or not text.strip():
            dur = write_silence_wav(out_wav, fallback_seconds)
            return SceneAudioResult(scene_index, out_wav, dur, used_tts=False)

        kokoro = self._get_kokoro()
        if kokoro is None:
            dur = write_silence_wav(out_wav, fallback_seconds)
            return SceneAudioResult(scene_index, out_wav, dur, used_tts=False)

        try:
            import soundfile as sf

            samples, sr = kokoro.create(text=text.strip(), voice=voice, speed=1.0, lang="en-us")
            sf.write(str(out_wav), samples, sr)
            dur = len(samples) / float(sr)
            return SceneAudioResult(scene_index, out_wav, dur, used_tts=True)
        except Exception as exc:
            logger.warning("TTS synthesis failed on scene %d (%s); writing silence.", scene_index, exc)
            dur = write_silence_wav(out_wav, fallback_seconds)
            return SceneAudioResult(scene_index, out_wav, dur, used_tts=False)


def adjust_scene_waits_for_audio(code: str, draft_duration: float, audio_duration: float) -> str:
    """Tune trailing self.wait(...) in scene code so final render matches narration length."""
    if draft_duration <= 0.1 or audio_duration <= 0.1:
        return code
    delta = audio_duration - draft_duration
    if abs(delta) < 0.35:
        return code

    lines = code.splitlines()
    # Find last self.wait(...) inside construct
    wait_re = re.compile(r"^(\s*)self\.wait\(\s*([0-9]+(?:\.[0-9]+)?)\s*\)(.*)$")
    for i in range(len(lines) - 1, -1, -1):
        m = wait_re.match(lines[i])
        if m:
            indent, num_str, suffix = m.groups()
            old_wait = float(num_str)
            new_wait = max(0.3, min(35.0, old_wait + delta))
            lines[i] = f"{indent}self.wait({new_wait:.2f}){suffix}"
            return "\n".join(lines) + "\n"

    # If no trailing wait found, append one at construct indentation
    if delta > 0:
        for i in range(len(lines) - 1, -1, -1):
            if "self.play(" in lines[i]:
                indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
                lines.insert(i + 1, f"{indent}self.wait({min(30.0, delta):.2f})")
                return "\n".join(lines) + "\n"
    return code


def time_stretch_audio_to_match(
    in_wav: Path,
    out_wav: Path,
    target_video_seconds: float,
    tempo_min: float = 0.9,
    tempo_max: float = 1.1,
) -> float:
    """Gently time-stretch audio within [0.9x, 1.1x] and pad/align to match scene video."""
    audio_dur = measure_wav_duration(in_wav)
    if target_video_seconds <= 0.1 or audio_dur <= 0.1:
        out_wav.write_bytes(in_wav.read_bytes())
        return audio_dur

    ratio = audio_dur / target_video_seconds
    clamped_tempo = max(tempo_min, min(tempo_max, ratio))

    filters: list[str] = []
    if abs(clamped_tempo - 1.0) > 0.01:
        filters.append(f"atempo={clamped_tempo:.4f}")
    # Pad tail silence if audio is slightly shorter than video, never clipping speech
    filters.append(f"apad=whole_dur={target_video_seconds:.3f}")

    cmd = [
        "ffmpeg",
        "-y",
        "-i",
        str(in_wav),
        "-af",
        ",".join(filters),
        "-ar",
        "44100",
        "-ac",
        "1",
        str(out_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    if proc.returncode == 0 and out_wav.exists():
        return measure_wav_duration(out_wav)
    out_wav.write_bytes(in_wav.read_bytes())
    return audio_dur
