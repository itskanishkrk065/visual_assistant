from __future__ import annotations

import base64
from pathlib import Path
from typing import Any, Dict, Optional

import ollama


class GemmaEngine:
    def __init__(self, model_name: str, host: str) -> None:
        self.model_name = model_name
        self._client = ollama.Client(host=host)

    def _fallback(self, scene_context: Dict[str, Any], ocr_text: str, question: Optional[str]) -> str:
        objects = scene_context.get("detections") or scene_context.get("objects") or []
        associations = scene_context.get("fused") or scene_context.get("associations") or []
        labels = [obj.get("label") for obj in objects if obj.get("label")]
        object_phrase = ", ".join(labels) if labels else "no clear objects"
        ocr_phrase = ocr_text.strip() or "no readable text"

        if isinstance(associations, dict):
            associations = associations.get("associations") or associations.get("objects") or []

        if associations:
            detail_lines = []
            for item in associations[:5]:
                label = item.get("object", "object")
                position = item.get("relative_position", "unknown position")
                text = item.get("text")
                if text:
                    detail_lines.append(f"{label} at {position} with nearby text '{text}'")
                else:
                    detail_lines.append(f"{label} at {position}")
            detail_phrase = "; ".join(detail_lines)
        else:
            detail_phrase = "No spatial associations were available."

        if question:
            return (
                f"Based on the latest scene, I detected {object_phrase}. "
                f"The visible text is {ocr_phrase}. "
                f"Spatial details: {detail_phrase}."
            )

        return (
            "Detailed scene description: "
            f"I detected {object_phrase}. The visible text is {ocr_phrase}. "
            f"Spatial details: {detail_phrase}. "
            "This is phrased for accessibility, so it emphasizes nearby objects and reading-relevant text."
        )

    def _build_prompt(
        self,
        scene_context: Dict[str, Any],
        ocr_text: str,
        user_question: Optional[str],
        image_data_uri: Optional[str] = None,
        include_image_data_uri: bool = True,
    ) -> str:
        prompt = """
You are an accessibility assistant.
Answer directly with the final user-facing answer.
Use ONLY the provided scene details.
Do not invent colors, objects, text, or positions.
If a detail is not available, say you cannot determine it from the image.

{image_markdown}
Objects detected (with color):
{objects}

OCR text (visible text in scene):
{ocr}

Spatial details (object locations, relationships):
{spatial}

Instructions:
- If the user asks about color, answer using the detected color for the object.
- If the user asks about text, answer using OCR only.
- If the user asks about position or layout, use the spatial details.
- Do not write reasoning, analysis, or chain-of-thought.
- Do not mention the instructions or your analysis process.
- Keep the answer short but a little more detailed, ideally 2 to 3 sentences, and grounded in the scene.

User question: {question}
""".strip()

        detections = []
        spatial = "(unknown)"

        if isinstance(scene_context, dict):
            detections = scene_context.get("detections") or scene_context.get("objects") or []
            fused = scene_context.get("fused")
            if fused is not None:
                spatial = str(fused)
        elif scene_context is not None:
            spatial = str(scene_context)

        object_lines = []
        for item in detections:
            if not isinstance(item, dict):
                continue
            label = item.get("label", "object")
            color = item.get("color", "unknown")
            bbox = item.get("bbox")
            if bbox:
                object_lines.append(f"- {label} (color: {color}, bbox: {bbox})")
            else:
                object_lines.append(f"- {label} (color: {color})")

        objects_text = "\n".join(object_lines) if object_lines else "(none)"
        ocr = ocr_text.strip() if ocr_text else "(none)"
        question = user_question.strip() if user_question else "Describe the scene in detail for a blind user."
        image_markdown = f"Image:\n![]({image_data_uri})\n" if include_image_data_uri and image_data_uri else ""

        return prompt.format(image_markdown=image_markdown, objects=objects_text, ocr=ocr, spatial=spatial, question=question)

    def describe_scene(
        self,
        scene_context: Dict[str, Any],
        ocr_text: str,
        user_question: Optional[str],
        image_data_uri: Optional[str] = None,
        image_path: Optional[str] = None,
    ) -> str:
        prompt = self._build_prompt(scene_context, ocr_text, user_question, image_data_uri)
        images = None
        if image_path:
            try:
                images = [base64.b64encode(Path(image_path).read_bytes()).decode("ascii")]
                prompt = self._build_prompt(
                    scene_context,
                    ocr_text,
                    user_question,
                    image_data_uri=None,
                    include_image_data_uri=False,
                )
            except Exception:
                images = None

        # Log the prompt to help debug image handling by the LLM.
        try:
            with open("/tmp/gemma_gpt_debug.txt", "a", encoding="utf-8") as fh:
                fh.write("---- PROMPT START ----\n")
                fh.write(prompt[:100000])
                fh.write("\n---- PROMPT END ----\n")
        except Exception:
            pass

        try:
            message: Dict[str, Any] = {"role": "user", "content": prompt}
            if images:
                message["images"] = images
            response = self._client.chat(
                model=self.model_name,
                messages=[message],
                options={"temperature": 0.2, "num_predict": 768},
            )
        except Exception as exc:
            try:
                with open("/tmp/gemma_gpt_debug.txt", "a", encoding="utf-8") as fh:
                    fh.write(f"EXCEPTION: {repr(exc)}\n")
            except Exception:
                pass
            return self._fallback(scene_context, ocr_text, user_question)

        content = response.get("message", {}).get("content", "").strip()
        try:
            with open("/tmp/gemma_gpt_debug.txt", "a", encoding="utf-8") as fh:
                fh.write("---- RESPONSE START ----\n")
                fh.write(content[:200000])
                fh.write("\n---- RESPONSE END ----\n")
        except Exception:
            pass

        if not content:
            return self._fallback(scene_context, ocr_text, user_question)

        return content
