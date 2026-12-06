import json
import os
import time
from PIL import Image
from rapidocr import RapidOCR
from tqdm import tqdm


class OCRLayoutExtractor:
    def __init__(self):
        self.engine = RapidOCR()

    def extract(self, image_path):
        start_time = time.time()
        with Image.open(image_path) as img:
            width, height = img.size

        result = self.engine(image_path)
        tokens = []

        if result is not None and getattr(result, "txts", None):
            for box, text, score in zip(result.boxes, result.txts, result.scores):
                # Convert 4-point polygon to [x1, y1, x2, y2]
                xs = [float(pt[0]) for pt in box]
                ys = [float(pt[1]) for pt in box]
                x1, y1, x2, y2 = min(xs), min(ys), max(xs), max(ys)

                tokens.append({
                    "text": str(text).strip(),
                    "confidence": round(float(score), 4),
                    "bbox": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
                    # Normalized center (0.0 to 1.0) for layout/spatial distance checks
                    "norm_center": [
                        round(((x1 + x2) / 2) / width, 4),
                        round(((y1 + y2) / 2) / height, 4)
                    ]
                })

        latency_ms = round((time.time() - start_time) * 1000, 2)
        return {
            "image_width": width,
            "image_height": height,
            "ocr_latency_ms": latency_ms,
            "tokens": tokens
        }


def run_pilot_extraction():
    pilot_path = os.path.join("data", "processed", "cord_pilot.json")
    output_path = os.path.join("data", "processed", "cord_ocr_evidence.json")

    with open(pilot_path, "r", encoding="utf-8") as f:
        samples = json.load(f)

    extractor = OCRLayoutExtractor()
    evidence_db = {}

    for sample in tqdm(samples, desc="Extracting OCR + Layout"):
        sid = sample["sample_id"]
        evidence_db[sid] = extractor.extract(sample["image_path"])

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(evidence_db, f, indent=2, ensure_ascii=False)

    print(f"\nSUCCESS: Extracted OCR + Layout evidence for {len(evidence_db)} receipts.")
    print(f"Saved to: {output_path}")

    # Quick sanity check on the first receipt
    first_id = samples[0]["sample_id"]
    first_tokens = evidence_db[first_id]["tokens"]
    print(f"\nSample ({first_id}) | Ground Truth: {samples[0]['ground_truth']} | Tokens found: {len(first_tokens)}")
    print("First 5 extracted tokens:")
    for t in first_tokens[:5]:
        print(" ", t)


if __name__ == "__main__":
    run_pilot_extraction()