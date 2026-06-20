from __future__ import annotations

from typing import Any, Dict, List, Tuple


def _bbox_area(bbox: Dict[str, float]) -> float:
    return max(0.0, bbox["x2"] - bbox["x1"]) * max(0.0, bbox["y2"] - bbox["y1"])


def _intersection_over_union(a: Dict[str, float], b: Dict[str, float]) -> float:
    x1 = max(a["x1"], b["x1"])
    y1 = max(a["y1"], b["y1"])
    x2 = min(a["x2"], b["x2"])
    y2 = min(a["y2"], b["y2"])

    inter_area = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter_area == 0:
        return 0.0

    union_area = _bbox_area(a) + _bbox_area(b) - inter_area
    return inter_area / union_area if union_area else 0.0


def _center(bbox: Dict[str, float]) -> Tuple[float, float]:
    return ((bbox["x1"] + bbox["x2"]) / 2.0, (bbox["y1"] + bbox["y2"]) / 2.0)


def _distance(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _relative_position(bbox: Dict[str, float], width: float, height: float) -> str:
    x_center, y_center = _center(bbox)
    horizontal = "left" if x_center < width / 3 else "right" if x_center > 2 * width / 3 else "center"
    vertical = "top" if y_center < height / 3 else "bottom" if y_center > 2 * height / 3 else "middle"
    return f"{vertical}-{horizontal}"


class FusionEngine:
    def fuse(self, detections: List[Dict[str, Any]], ocr_result: Any) -> Dict[str, Any]:
        associations: List[Dict[str, Any]] = []
        image_width = 1.0
        image_height = 1.0

        if detections:
            first_bbox = detections[0]["bbox"]
            image_width = max(image_width, first_bbox.get("x2", 1.0))
            image_height = max(image_height, first_bbox.get("y2", 1.0))

        for det in detections:
            det_bbox = det["bbox"]
            det_center = _center(det_bbox)
            best_match = None
            best_score = 0.0

            for ocr_box in ocr_result.boxes:
                ocr_bbox = ocr_box["bbox"]
                iou = _intersection_over_union(det_bbox, ocr_bbox)
                if iou >= 0.2 and iou > best_score:
                    best_score = iou
                    best_match = ocr_box

            if best_match is None:
                for ocr_box in ocr_result.boxes:
                    dist = _distance(det_center, _center(ocr_box["bbox"]))
                    if best_match is None or dist < best_score:
                        best_score = dist
                        best_match = ocr_box

            association = {
                "object": det["label"],
                "confidence": det["confidence"],
                "bbox": det_bbox,
                "relative_position": _relative_position(det_bbox, image_width, image_height),
                "text": best_match["text"] if best_match else None,
            }
            associations.append(association)

        return {
            "objects": detections,
            "ocr_text": ocr_result.text,
            "associations": associations,
        }
