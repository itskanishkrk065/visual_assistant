from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List

import pytesseract
from PIL import Image


@dataclass
class OCRResult:
    text: str
    boxes: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return {"text": self.text, "boxes": self.boxes}


class OCREngine:
    def extract_text(self, image: Image.Image) -> OCRResult:
        data = pytesseract.image_to_data(image, output_type=pytesseract.Output.DICT)
        boxes: List[Dict[str, Any]] = []
        texts: List[str] = []

        for i in range(len(data.get("text", []))):
            text = (data["text"][i] or "").strip()
            conf = float(data["conf"][i]) if data["conf"][i] != "-1" else -1.0

            if text and conf > 0:
                x, y, w, h = (
                    int(data["left"][i]),
                    int(data["top"][i]),
                    int(data["width"][i]),
                    int(data["height"][i]),
                )
                boxes.append(
                    {
                        "text": text,
                        "confidence": conf,
                        "bbox": {"x1": x, "y1": y, "x2": x + w, "y2": y + h},
                    }
                )
                texts.append(text)

        return OCRResult(text=" ".join(texts), boxes=boxes)
