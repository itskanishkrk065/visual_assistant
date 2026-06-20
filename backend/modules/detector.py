from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

from PIL import Image
from ultralytics import YOLO


class YoloDetector:
    def __init__(self, model_path: Path) -> None:
        self.model_path = model_path
        self._model = None

    def _load_model(self) -> YOLO:
        if self._model is None:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"YOLO model not found at {self.model_path}. Place yolov8n.pt there."
                )
            self._model = YOLO(str(self.model_path))
        return self._model

    def detect(self, image: Image.Image) -> List[Dict[str, Any]]:
        model = self._load_model()
        results = model.predict(source=image, verbose=False)
        detections: List[Dict[str, Any]] = []

        if not results:
            return detections

        result = results[0]
        if result.boxes is None:
            return detections

        for box in result.boxes:
            cls_id = int(box.cls[0].item())
            label = result.names.get(cls_id, str(cls_id))
            confidence = float(box.conf[0].item())
            x1, y1, x2, y2 = [float(coord) for coord in box.xyxy[0].tolist()]
            detections.append(
                {
                    "label": label,
                    "confidence": confidence,
                    "bbox": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
                }
            )

        return detections
