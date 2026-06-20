xxxx# Offline Visual Assistant

This project provides an offline AI pipeline for visually impaired users. It combines object detection, OCR, lightweight reasoning, and text-to-speech in a modular FastAPI backend.

## Features
- Fully offline processing (no cloud APIs)
- YOLOv8 Nano object detection
- Tesseract OCR for text extraction
- Fusion layer to associate text with objects
- Local Gemma reasoning via Ollama in Docker (fallback if Ollama/model is unavailable)
- Text-to-speech output

## Project Structure
```
visual_assistant/
├── backend/
│   ├── app.py
│   ├── requirements.txt
│   ├── Dockerfile
│   ├── modules/
│   ├── models/
│   ├── input_images/
│   └── outputs/
├── docker-compose.yml
└── README.md
```

## Setup (Docker recommended)
This project is intended to run from Docker so it can move cleanly between machines,
including a Windows laptop with Docker Desktop.

```
docker compose up --build
```

The compose stack starts:
- `backend` on `http://localhost:8000`
- `ollama` on `http://localhost:11434`
- `ollama-pull`, a one-time helper that pulls the configured model into the
  persistent `ollama_data` Docker volume

The backend stores the latest scene context at:

```
backend/outputs/latest_scene_context.json
```

That file is mounted into Docker, so follow-up questions still have scene context
after a backend restart.

## Setup (Local without Docker)
1. Place YOLO model at: `backend/models/yolo/yolov8n.pt`
2. Ensure Ollama is running locally and the model is available:

```
ollama pull gemma4:e2b
ollama serve
```
3. Install dependencies:

```
cd visual_assistant/backend
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

4. Run the API:

```
uvicorn app:app --host 0.0.0.0 --port 8000
```

## API Usage

### Analyze Image
```
curl -X POST "http://localhost:8000/analyze-image" \
  -F "image=@/path/to/image.jpg"
```

Response:
```
{
  "objects": [],
  "ocr_text": "",
  "scene_description": "...",
  "audio_output_path": "..."
}
```

### Ask Question
Run this only after `/analyze-image` has completed at least once. The backend
uses the latest analyzed scene context for follow-up answers.

```
curl -X POST "http://localhost:8000/ask-question" \
  -H "Content-Type: application/json" \
  -d '{"question": "What objects are nearby?"}'
```

## Notes
- In Docker, the Gemma engine calls Ollama at `http://ollama:11434`.
- For local non-Docker runs, set `OLLAMA_HOST` if your Ollama server is elsewhere.
- If Ollama is unavailable, the API falls back to a simple template response.
- For best OCR results, use clear, high-contrast images.
