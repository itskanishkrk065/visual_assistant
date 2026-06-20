from __future__ import annotations

import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np
import scipy.signal
import scipy.io.wavfile


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    language: Optional[str] = None


class SpeechToTextError(RuntimeError):
    pass


class SpeechToTextEngine:
    """Offline speech-to-text using Whisper.

    Design goals:
    - Load the Whisper model once.
    - Fully offline at runtime (no cloud calls).
    - Prefer decoding WAV locally (no ffmpeg required).

    Notes:
    - For non-WAV formats (mp3/m4a/ogg), Whisper typically uses ffmpeg.
      This engine will only support those formats if ffmpeg is available.
    """

    def __init__(
        self,
        model_name: str = "tiny",
        download_root: Optional[Path] = None,
    ) -> None:
        self.model_name = model_name
        self.download_root = download_root
        self._model = None

    def load_model(self) -> None:
        if self._model is not None:
            return

        try:
            import whisper  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise SpeechToTextError(
                "Whisper is not installed. Ensure `openai-whisper` is in requirements.txt."
            ) from exc

        try:
            self._model = whisper.load_model(
                self.model_name,
                download_root=str(self.download_root) if self.download_root else None,
            )
        except Exception as exc:
            root_msg = (
                f"Failed to load Whisper model '{self.model_name}'. "
                "If you're running fully offline, pre-download the model weights first."
            )
            raise SpeechToTextError(root_msg) from exc

    def _decode_wav_16k_mono(self, wav_path: Path) -> np.ndarray:
        try:
            sr, audio = scipy.io.wavfile.read(str(wav_path))
        except Exception as exc:
            raise SpeechToTextError(
                "Invalid WAV data. Please upload/record an uncompressed .wav file."
            ) from exc

        if audio.ndim == 2:
            audio = audio.mean(axis=1)

        if audio.dtype == np.int16:
            audio_f = audio.astype(np.float32) / 32768.0
        elif audio.dtype == np.int32:
            audio_f = audio.astype(np.float32) / 2147483648.0
        elif audio.dtype == np.uint8:
            audio_f = (audio.astype(np.float32) - 128.0) / 128.0
        else:
            audio_f = audio.astype(np.float32)
            max_abs = float(np.max(np.abs(audio_f))) if audio_f.size else 1.0
            if max_abs > 0:
                audio_f = audio_f / max_abs

        if sr != 16000:
            gcd = np.gcd(int(sr), 16000)
            up = 16000 // gcd
            down = int(sr) // gcd
            audio_f = scipy.signal.resample_poly(audio_f, up, down).astype(np.float32)

        return audio_f

    def _ensure_audio_numpy(
        self, audio: Union[Path, bytes], filename_hint: str
    ) -> Tuple[np.ndarray, Optional[str]]:
        suffix = Path(filename_hint).suffix.lower()

        with tempfile.TemporaryDirectory() as tmpdir:
            tmpdir_path = Path(tmpdir)
            if isinstance(audio, bytes):
                in_path = tmpdir_path / ("input" + (suffix if suffix else ".wav"))
                in_path.write_bytes(audio)
            else:
                in_path = audio

            if in_path.suffix.lower() == ".wav":
                return self._decode_wav_16k_mono(in_path), None

            # Non-wav formats require ffmpeg in most setups
            if shutil.which("ffmpeg") is None:
                raise SpeechToTextError(
                    "Unsupported audio format without ffmpeg. "
                    "Please upload a .wav file for fully offline transcription."
                )

            # If ffmpeg exists, fall back to Whisper's loader via a temp file
            return np.array([]), str(in_path)

    def transcribe_audio(
        self,
        audio: Union[Path, bytes],
        filename_hint: str = "audio.wav",
    ) -> TranscriptionResult:
        self.load_model()

        if self._model is None:
            raise SpeechToTextError("Whisper model not loaded")

        try:
            import whisper  # type: ignore
        except Exception as exc:  # pragma: no cover
            raise SpeechToTextError("Whisper import failed") from exc

        audio_np, path_for_whisper = self._ensure_audio_numpy(audio, filename_hint)

        if path_for_whisper:
            result = whisper.transcribe(self._model, path_for_whisper, fp16=False)
        else:
            result = whisper.transcribe(self._model, audio_np, fp16=False)

        text = (result.get("text") or "").strip()
        lang = result.get("language")

        if not text:
            raise SpeechToTextError("No speech detected or transcription failed")

        return TranscriptionResult(text=text, language=lang)


def build_stt_from_env() -> SpeechToTextEngine:
    model = os.getenv("WHISPER_MODEL", "tiny")
    root = os.getenv("WHISPER_DOWNLOAD_ROOT")
    download_root = Path(root) if root else None
    engine = SpeechToTextEngine(model_name=model, download_root=download_root)
    engine.load_model()
    return engine
