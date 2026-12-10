"""Local speech-to-text for meeting minutes and voice questions.

faster-whisper (CTranslate2 Whisper) with Silero voice-activity detection (VAD):
VAD finds the stretches that contain speech, so silence and background noise are
skipped before transcription. Runs on the NVIDIA GPU (float16) when CUDA libraries
are present, otherwise on the CPU (int8). Audio is processed in a temp file and deleted.
"""
from __future__ import annotations

import os
import sys
import threading
from pathlib import Path

from .settings import MODELS_DIR

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg", ".webm", ".opus", ".aac", ".mp4", ".wma"}
_lock = threading.Lock()
_model = None
_device = "not loaded"


def _add_cuda_dlls() -> None:
    """pip's nvidia-cublas-cu12 / nvidia-cudnn-cu12 put DLLs in site-packages; Windows must be told."""
    if os.name != "nt":
        return
    for base in map(Path, sys.path):
        nvidia = base / "nvidia"
        if nvidia.is_dir():
            for sub in nvidia.iterdir():
                bin_dir = sub / "bin"
                if bin_dir.is_dir():
                    try:
                        os.add_dll_directory(str(bin_dir))
                    except OSError:
                        pass
                    os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


def model_dir(size: str) -> Path:
    return MODELS_DIR / f"whisper-{size}"


def load(size: str = "small", device: str = "auto"):
    global _model, _device
    with _lock:
        if _model is not None:
            return _model
        from faster_whisper import WhisperModel
        path = model_dir(size)
        if not (path / "model.bin").exists():
            # One-time download (needs internet once); afterwards it loads from models/ offline.
            from faster_whisper import download_model
            download_model(size, output_dir=str(path))
        source, local_only = str(path), True
        attempts = [("cuda", "float16"), ("cpu", "int8")] if device in ("auto", "cuda") else [("cpu", "int8")]
        if device in ("auto", "cuda"):
            _add_cuda_dlls()
        last = None
        for dev, compute in attempts:
            try:
                model = WhisperModel(source, device=dev, compute_type=compute, local_files_only=local_only,
                                     download_root=str(MODELS_DIR / "whisper-cache"))
                # tiny warm-up so CUDA errors (missing cuDNN) surface now, not mid-meeting
                import numpy as np
                list(model.transcribe(np.zeros(16000, dtype=np.float32), beam_size=1)[0])
                _model, _device = model, f"{dev} ({compute})"
                return _model
            except Exception as exc:  # fall back to CPU
                last = exc
        raise RuntimeError(f"Whisper could not start: {last}")


def device() -> str:
    return _device


def transcribe(path: Path, size: str = "small", device_pref: str = "auto", language: str | None = None) -> dict:
    model = load(size, device_pref)
    segments, info = model.transcribe(str(path), vad_filter=True, beam_size=5, language=language,
                                      vad_parameters={"min_silence_duration_ms": 500},
                                      condition_on_previous_text=False)
    rows = []
    for seg in segments:
        text = seg.text.strip()
        if text:
            rows.append({"start": round(seg.start, 1), "end": round(seg.end, 1), "text": text})
    if not rows:
        raise ValueError("No speech was detected in the recording.")
    speech = sum(r["end"] - r["start"] for r in rows)
    # A pause of >1.2 s usually means the speaker changed; mark turns so minutes read naturally.
    turn, last_end = 1, None
    for r in rows:
        if last_end is not None and r["start"] - last_end > 1.2:
            turn += 1
        r["turn"] = turn
        last_end = r["end"]

    def stamp(s):
        return f"{int(s // 60):02d}:{int(s % 60):02d}"

    transcript = "\n".join(f"[{stamp(r['start'])}] {r['text']}" for r in rows)
    return {"transcript": transcript, "segments": rows, "language": info.language,
            "language_probability": round(info.language_probability, 2), "duration_s": round(info.duration, 1),
            "speech_s": round(speech, 1), "voice_activity_percent": round(100 * speech / max(info.duration, 0.1)),
            "turns": turn, "device": _device}
