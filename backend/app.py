from __future__ import annotations

import io
import json
import os
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional
import re
from collections import Counter
import base64
from PIL import Image

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from modules.detector import YoloDetector
from modules.fusion import FusionEngine
from modules.gemma_engine import GemmaEngine
from modules.ocr import OCREngine
from modules.speech_to_text import SpeechToTextError, SpeechToTextEngine
from modules.tts import TTSEngine
from modules.utils import load_image, preprocess_image, safe_filename, extract_dominant_color

BASE_DIR = Path(__file__).resolve().parent
INPUT_DIR = BASE_DIR / "input_images"
OUTPUT_DIR = BASE_DIR / "outputs"
SCENE_STATE_FILE = OUTPUT_DIR / "latest_scene_context.json"

INPUT_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
app = FastAPI(title="Offline Visual Assistant", version="0.1.0")

STATIC_DIR = BASE_DIR / "static"
app.mount("/outputs", StaticFiles(directory=str(OUTPUT_DIR)), name="outputs")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def root() -> FileResponse:
    return FileResponse(str(STATIC_DIR / "index.html"))


def _get_env_path(name: str, default: Path) -> Path:
    value = os.getenv(name)
    return Path(value) if value else default


yolo_model_path = _get_env_path("YOLO_MODEL_PATH", BASE_DIR / "models" / "yolo" / "yolov8n.pt")
ollama_host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
ollama_model = os.getenv("OLLAMA_MODEL", "gemma4:e2b")


detector = YoloDetector(model_path=yolo_model_path)
ocr_engine = OCREngine()
fusion_engine = FusionEngine()
gemma_engine = GemmaEngine(model_name=ollama_model, host=ollama_host)
tts_engine = TTSEngine()
stt_engine = SpeechToTextEngine(
    model_name=os.getenv("WHISPER_MODEL", "tiny"),
    download_root=Path(os.getenv("WHISPER_DOWNLOAD_ROOT", str(BASE_DIR / "models" / "whisper"))),
)

try:
    stt_engine.load_model()
except Exception:
    # Allow the service to start even if Whisper weights are not present yet.
    # /voice-question will surface a clear error.
    pass


class AskQuestionRequest(BaseModel):
    chat_id: str
    question: str


class AskQuestionResponse(BaseModel):
    answer: str


class AnalyzeImageResponse(BaseModel):
    chat_id: str
    objects: List[Dict[str, Any]]
    ocr_text: str
    scene_description: str
    audio_output_path: Optional[str]


class VoiceQuestionResponse(BaseModel):
    chat_id: str
    transcribed_question: str
    answer: str
    audio_output_path: Optional[str]


class ChatHistoryManager:
    def __init__(self, outputs_dir: Path) -> None:
        self._outputs_dir = outputs_dir
        self._lock = threading.Lock()

    def _get_chat_file(self, chat_id: str) -> Path:
        safe_id = re.sub(r"[^A-Za-z0-9._-]", "", chat_id)
        return self._outputs_dir / f"chat_{safe_id}.json"

    def create_chat(self, context: Dict[str, Any]) -> str:
        with self._lock:
            chat_id = str(uuid.uuid4())
            context["chat_id"] = chat_id
            context["messages"] = []
            context["created_at"] = time.time()
            
            chat_file = self._get_chat_file(chat_id)
            chat_file.parent.mkdir(parents=True, exist_ok=True)
            tmp_file = chat_file.with_suffix(".tmp")
            tmp_file.write_text(json.dumps(context, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp_file.replace(chat_file)
            return chat_id

    def get_chat(self, chat_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            chat_file = self._get_chat_file(chat_id)
            if not chat_file.exists():
                return None
            try:
                return json.loads(chat_file.read_text(encoding="utf-8"))
            except Exception:
                return None

    def update_chat(self, chat_id: str, updates: Dict[str, Any]) -> None:
        with self._lock:
            chat_file = self._get_chat_file(chat_id)
            if not chat_file.exists():
                return
            try:
                data = json.loads(chat_file.read_text(encoding="utf-8"))
                data.update(updates)
                tmp_file = chat_file.with_suffix(".tmp")
                tmp_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp_file.replace(chat_file)
            except Exception:
                pass

    def add_message(self, chat_id: str, role: str, text: str, audio_output_path: Optional[str] = None) -> None:
        with self._lock:
            chat_file = self._get_chat_file(chat_id)
            if not chat_file.exists():
                return
            try:
                data = json.loads(chat_file.read_text(encoding="utf-8"))
                if "messages" not in data:
                    data["messages"] = []
                data["messages"].append({
                    "role": role,
                    "text": text,
                    "audio_output_path": audio_output_path,
                    "created_at": time.time()
                })
                tmp_file = chat_file.with_suffix(".tmp")
                tmp_file.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
                tmp_file.replace(chat_file)
            except Exception:
                pass

    def list_chats(self) -> List[Dict[str, Any]]:
        with self._lock:
            chats = []
            for path in self._outputs_dir.glob("chat_*.json"):
                try:
                    data = json.loads(path.read_text(encoding="utf-8"))
                    chats.append({
                        "chat_id": data.get("chat_id"),
                        "image_filename": data.get("image_filename"),
                        "image_data_uri": data.get("image_data_uri"),
                        "description": data.get("description"),
                        "created_at": data.get("created_at", 0)
                    })
                except Exception:
                    continue
            chats.sort(key=lambda x: x.get("created_at", 0), reverse=True)
            return chats

    def delete_chat(self, chat_id: str) -> bool:
        with self._lock:
            chat_file = self._get_chat_file(chat_id)
            if chat_file.exists():
                try:
                    chat_file.unlink()
                    return True
                except Exception:
                    return False
            return False


chat_manager = ChatHistoryManager(OUTPUT_DIR)


def _deterministic_color_answer(question: str, context: Dict[str, Any]) -> Optional[str]:
    """If the question asks about an object's color, answer deterministically from detections.

    Returns an answer string when deterministically handled, otherwise None.
    """
    q = question.lower().strip()
    if "color" not in q:
        return None

    # Try to extract a target noun from common phrasings
    # Examples: 'what is the color of the couch', 'what color is the couch'
    m = re.search(r"color of the ([a-z0-9_\- ]+)", q)
    if not m:
        m = re.search(r"what color is the ([a-z0-9_\- ]+)", q)
    target = m.group(1).strip() if m else None

    # If no explicit target, attempt to match any known label mentioned
    detections: List[Dict[str, Any]] = context.get("detections", [])
    labels = [d.get("label", "").lower() for d in detections]

    match_label = None
    if target:
        # find best matching label token contained in target
        for lbl in set(labels):
            if lbl and lbl in target:
                match_label = lbl
                break
    else:
        # find any label mentioned in the question
        for lbl in set(labels):
            if lbl and lbl in q:
                match_label = lbl
                break

    if not match_label:
        return None

    # Gather colors for all detections matching the label
    colors = [d.get("color") for d in detections if d.get("label", "").lower() == match_label and d.get("color")]
    if not colors:
        return f"I can see a {match_label}, but I couldn't determine its color."

    # Choose the most common color among matches
    most_common = Counter(colors).most_common(1)[0][0]
    return f"The {match_label} appears mostly {most_common}."


@app.post("/analyze-image", response_model=AnalyzeImageResponse)
async def analyze_image(image: UploadFile = File(...)) -> AnalyzeImageResponse:
    try:
        raw_bytes = await image.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Empty image payload")

        safe_name = safe_filename(image.filename or "image.jpg", default_ext=".jpg")
        unique_name = f"{int(time.time())}_{uuid.uuid4().hex[:8]}_{safe_name}"
        input_path = INPUT_DIR / unique_name
        input_path.write_bytes(raw_bytes)

        pil_image = load_image(io.BytesIO(raw_bytes))
        processed_image = preprocess_image(pil_image)

        detections = detector.detect(processed_image)
        # Add color to each detection
        for det in detections:
            det['color'] = extract_dominant_color(processed_image, det['bbox'])
        ocr_result = ocr_engine.extract_text(processed_image)
        fused = fusion_engine.fuse(detections, ocr_result)

        # Create a compact, compressed data URI of the image so Gemma can analyze pixels directly.
        try:
            img_copy = pil_image.copy()
            img_copy.thumbnail((800, 800))
            buf = io.BytesIO()
            img_copy.convert("RGB").save(buf, format="JPEG", quality=60)
            img_b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            image_data_uri = f"data:image/jpeg;base64,{img_b64}"
        except Exception:
            image_data_uri = None

        # Build a full scene context including detections (with color) and fused relations
        full_scene_context = {
            "detections": detections,
            "ocr": ocr_result.to_dict(),
            "fused": fused,
            "description": None,
            "colors": [det["color"] for det in detections],
            "image_filename": unique_name,
            "image_data_uri": image_data_uri,
            "updated_at": time.time(),
        }

        # Create a new chat session!
        chat_id = chat_manager.create_chat(full_scene_context)

        description = gemma_engine.describe_scene(
            scene_context=full_scene_context,
            ocr_text=ocr_result.text,
            user_question=None,
            image_data_uri=image_data_uri,
            image_path=str(input_path),
        )

        audio_path = None
        if description:
            audio_file = OUTPUT_DIR / f"{input_path.stem}.wav"
            created = tts_engine.speak_to_file(description, audio_file)
            audio_path = f"/outputs/{Path(created).name}"

        # Update the chat with the description and audio path
        chat_manager.update_chat(chat_id, {
            "description": description,
            "audio_output_path": audio_path,
            "updated_at": time.time()
        })

        return AnalyzeImageResponse(
            chat_id=chat_id,
            objects=detections,
            ocr_text=ocr_result.text,
            scene_description=description or "",
            audio_output_path=audio_path,
        )
    except HTTPException:
        raise
    except Exception as exc:  # pragma: no cover - defensive error handling
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@app.post("/ask-question", response_model=AskQuestionResponse)
async def ask_question(payload: AskQuestionRequest) -> AskQuestionResponse:
    context = chat_manager.get_chat(payload.chat_id)
    if not context:
        raise HTTPException(status_code=404, detail="Chat session not found")

    # First, try deterministic handlers for simple factual questions (color, visible text)
    det_answer = _deterministic_color_answer(payload.question, context)
    if det_answer is not None:
        answer = det_answer
    else:
        # Pass the full stored scene context so Gemma can use detections, colors, and spatial info
        image_filename = context.get("image_filename")
        image_path = str(INPUT_DIR / image_filename) if image_filename else None
        image_data_uri = context.get("image_data_uri")

        answer = gemma_engine.describe_scene(
            scene_context=context,
            ocr_text=context.get("ocr", {}).get("text", ""),
            user_question=payload.question,
            image_data_uri=image_data_uri,
            image_path=image_path,
        )

    # Append to chat history
    chat_manager.add_message(payload.chat_id, role="user", text=payload.question)
    chat_manager.add_message(payload.chat_id, role="assistant", text=answer)

    return AskQuestionResponse(answer=answer)


@app.post("/voice-question", response_model=VoiceQuestionResponse)
async def voice_question(
    audio: UploadFile = File(...),
    chat_id: str = Form(...)
) -> VoiceQuestionResponse:
    context = chat_manager.get_chat(chat_id)
    if not context:
        raise HTTPException(status_code=404, detail="Chat session not found")

    raw_bytes = await audio.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Empty audio payload")

    try:
        transcription = stt_engine.transcribe_audio(raw_bytes, filename_hint=audio.filename)
    except SpeechToTextError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    question_text = transcription.text

    # Deterministic shortcut for color and other simple factual queries
    det_answer = _deterministic_color_answer(question_text, context)
    if det_answer is not None:
        answer = det_answer
    else:
        image_filename = context.get("image_filename")
        image_path = str(INPUT_DIR / image_filename) if image_filename else None
        image_data_uri = context.get("image_data_uri")

        answer = gemma_engine.describe_scene(
            scene_context=context,
            ocr_text=context.get("ocr", {}).get("text", ""),
            user_question=question_text,
            image_data_uri=image_data_uri,
            image_path=image_path,
        )

    audio_path = None
    if answer:
        audio_file = OUTPUT_DIR / f"answer_{int(time.time())}_{uuid.uuid4().hex[:8]}.wav"
        created = tts_engine.speak_to_file(answer, audio_file)
        audio_path = f"/outputs/{Path(created).name}"

    # Append to chat history
    chat_manager.add_message(chat_id, role="user", text=question_text)
    chat_manager.add_message(chat_id, role="assistant", text=answer, audio_output_path=audio_path)

    return VoiceQuestionResponse(
        chat_id=chat_id,
        transcribed_question=question_text,
        answer=answer,
        audio_output_path=audio_path,
    )


@app.get("/chats")
async def list_chats() -> List[Dict[str, Any]]:
    return chat_manager.list_chats()


@app.get("/chats/{chat_id}")
async def get_chat(chat_id: str) -> Dict[str, Any]:
    chat = chat_manager.get_chat(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat not found")
    return chat


@app.delete("/chats/{chat_id}")
async def delete_chat(chat_id: str) -> Dict[str, Any]:
    success = chat_manager.delete_chat(chat_id)
    if not success:
        raise HTTPException(status_code=404, detail="Chat not found or could not be deleted")
    return {"status": "success", "message": "Chat deleted successfully"}
