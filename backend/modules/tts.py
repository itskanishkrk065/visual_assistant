from __future__ import annotations

import shutil
import subprocess
from pathlib import Path


class TTSEngine:
    """Convert text descriptions to speech using espeak-ng."""

    def __init__(self) -> None:
        self._espeak_bin = shutil.which("espeak-ng")

    def speak_to_file(self, text: str, output_path: Path) -> Path:
        """Generate WAV file with speech using espeak-ng."""
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Try to generate speech using espeak-ng
        if self._espeak_bin:
            try:
                subprocess.run(
                    [
                        self._espeak_bin,
                        "-w",
                        str(output_path),
                        "-s",
                        "150",
                        text,
                    ],
                    check=True,
                    capture_output=True,
                    timeout=30,
                )
                return output_path
            except Exception as e:
                pass

        # Fallback: save text description
        txt_path = output_path.with_suffix(".txt")
        txt_path.write_text(text, encoding="utf-8")
        return txt_path
