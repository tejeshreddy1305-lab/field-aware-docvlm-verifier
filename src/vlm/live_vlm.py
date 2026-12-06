import json
import re
import time
from google import genai
from google.genai import types


class LiveGeminiVLM:
    def __init__(self, api_key: str, model_id: str = "gemini-3.5-flash-lite"):
        self.client = genai.Client(api_key=api_key.strip())
        self.model_id = model_id

    def _load_image_part(self, image_path: str):
        with open(image_path, "rb") as f:
            img_bytes = f.read()
        mime = "image/jpeg" if image_path.lower().endswith((".jpg", ".jpeg")) else "image/png"
        return types.Part.from_bytes(data=img_bytes, mime_type=mime)

    def ask_raw(self, image_path: str, question: str) -> dict:
        """Standard Raw VLM call (Baseline — no verification middleware)."""
        start = time.time()
        img_part = self._load_image_part(image_path)
        prompt = (
            f"Answer the following question about this document concisely. "
            f"Return ONLY the exact extracted value (number, date, ID, or short text) as printed on the document.\n"
            f"Question: {question}"
        )
        resp = self.client.models.generate_content(
            model=self.model_id,
            contents=[prompt, img_part],
        )
        latency_ms = round((time.time() - start) * 1000, 1)
        answer = (resp.text or "").strip().strip('"').strip("'")
        return {"answer": answer, "latency_ms": latency_ms, "model": self.model_id}

    def self_correct(self, image_path: str, question: str, raw_answer: str, failure_reason: str, ocr_tokens: list) -> dict:
        """Evidence-Grounded Self-Correction: triggered only when our middleware catches a CONFLICT."""
        start = time.time()
        img_part = self._load_image_part(image_path)
        ocr_context = ", ".join([t["text"] for t in ocr_tokens[:60]])

        prompt = (
            f"Your previous answer to '{question}' was '{raw_answer}', which FAILED independent verification "
            f"(reason: {failure_reason}).\n"
            f"Here are the verified OCR text tokens extracted directly from the document:\n[{ocr_context}]\n\n"
            f"Re-examine the document carefully and return ONLY the exact corrected value from the document. "
            f"If the requested field truly does not exist on the document, reply exactly: NOT FOUND"
        )
        resp = self.client.models.generate_content(
            model=self.model_id,
            contents=[prompt, img_part],
        )
        latency_ms = round((time.time() - start) * 1000, 1)
        corrected = (resp.text or "").strip().strip('"').strip("'")
        return {"corrected_answer": corrected, "latency_ms": latency_ms}

    def auto_xray_extract(self, image_path: str) -> dict:
        """One-Click Document X-Ray: detects document type and extracts all key fields automatically."""
        start = time.time()
        img_part = self._load_image_part(image_path)
        prompt = (
            "Analyze this document and return ONLY a valid JSON object (no markdown fences) with this exact schema:\n"
            "{\n"
            '  "document_type": "Receipt | Invoice | Certificate | Marksheet | Form | ID | Other",\n'
            '  "fields": [\n'
            '    {"question": "What is the total amount?", "field_type": "AMOUNT", "claim": "<exact value>"},\n'
            '    {"question": "What is the date?", "field_type": "DATE", "claim": "<exact value>"},\n'
            '    {"question": "What is the invoice or document ID?", "field_type": "IDENTIFIER", "claim": "<exact value>"}\n'
            "  ]\n"
            "}\n"
            "Extract 3 to 6 key fields actually visible in the document (e.g., Total, Subtotal, Date, Invoice/Roll No, Vendor/Name). "
            "Use field_type from: AMOUNT, DATE, IDENTIFIER, TABLE_CELL, FIELD_ASSOCIATION."
        )
        resp = self.client.models.generate_content(
            model=self.model_id,
            contents=[prompt, img_part],
        )
        raw_text = (resp.text or "").strip()
        # Strip markdown code fences if present
        raw_text = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw_text, flags=re.MULTILINE).strip()
        try:
            parsed = json.loads(raw_text)
        except Exception:
            parsed = {"document_type": "Document", "fields": []}
        parsed["latency_ms"] = round((time.time() - start) * 1000, 1)
        return parsed
        