#!/bin/sh
set -eu

MODEL_PATH="${YOLO_MODEL_PATH:-/app/models/yolo/yolov8n.pt}"
MODEL_URL="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt"

mkdir -p "$(dirname "$MODEL_PATH")"

if [ ! -f "$MODEL_PATH" ]; then
  YOLO_MODEL_PATH="$MODEL_PATH" YOLO_MODEL_URL="$MODEL_URL" python - <<'PY'
import os
from pathlib import Path
from urllib.request import urlretrieve

model_path = Path(os.environ["YOLO_MODEL_PATH"])
model_url = os.environ["YOLO_MODEL_URL"]
model_path.parent.mkdir(parents=True, exist_ok=True)
urlretrieve(model_url, model_path)
print(f"Downloaded YOLO weights to {model_path}")
PY
fi

exec uvicorn app:app --host 0.0.0.0 --port 8000