import json
import os
import random
import re

random.seed(42)


def normalize_num(val):
    digits = re.sub(r"[^\d]", "", str(val))
    return digits


def perturb_digits(val):
    """Swap two digits or change a digit to simulate a subtle VLM numerical hallucination."""
    s = str(val)
    digit_indices = [i for i, ch in enumerate(s) if ch.isdigit()]
    if len(digit_indices) >= 2:
        i, j = digit_indices[-2], digit_indices[-1]
        chars = list(s)
        if chars[i] != chars[j]:
            chars[i], chars[j] = chars[j], chars[i]
            return "".join(chars)
    # Fallback: bump the first non-zero digit by 1
    for i in digit_indices:
        if s[i] != "9":
            return s[:i] + str(int(s[i]) + 1) + s[i + 1:]
    return s + "0"


def build_benchmark():
    vlm_path = os.path.join("data", "processed", "cord_vlm_predictions.json")
    ocr_path = os.path.join("data", "processed", "cord_ocr_evidence.json")
    out_path = os.path.join("data", "processed", "cord_verification_benchmark.json")

    with open(vlm_path, "r", encoding="utf-8") as f:
        vlm_preds = json.load(f)
    with open(ocr_path, "r", encoding="utf-8") as f:
        ocr_db = json.load(f)

    benchmark = []
    counts = {"SUPPORTED": 0, "CONFLICT": 0, "INSUFFICIENT_EVIDENCE": 0}

    for item in vlm_preds:
        sid = item["sample_id"]
        gt = item["ground_truth"]
        vlm_ans = item["vlm_answer"]
        ocr_tokens = ocr_db.get(sid, {}).get("tokens", [])

        gt_norm = normalize_num(gt)
        vlm_norm = normalize_num(vlm_ans)

        # 1. Original VLM prediction
        is_correct = (gt_norm != "" and gt_norm == vlm_norm)
        label = "SUPPORTED" if is_correct else "CONFLICT"
        reason = "none" if is_correct else "natural_vlm_error"

        benchmark.append({
            "case_id": f"{sid}_orig",
            "sample_id": sid,
            "question": item["question"],
            "field_type": "AMOUNT",
            "ground_truth": gt,
            "claim": vlm_ans,
            "expected_verdict": label,
            "error_type": reason,
            "source": "raw_vlm"
        })
        counts[label] += 1

        # 2. Controlled digit-swap CONFLICT (tests numerical verification)
        if is_correct:
            swapped = perturb_digits(gt)
            benchmark.append({
                "case_id": f"{sid}_digit_swap",
                "sample_id": sid,
                "question": item["question"],
                "field_type": "AMOUNT",
                "ground_truth": gt,
                "claim": swapped,
                "expected_verdict": "CONFLICT",
                "error_type": "numerical_mismatch",
                "source": "perturbed_digit_swap"
            })
            counts["CONFLICT"] += 1

            # 3. Controlled wrong-field CONFLICT (a real number from the same receipt, but NOT the total!)
            # This specifically exposes why naive OCR-only matching fails.
            other_nums = [
                t["text"] for t in ocr_tokens
                if normalize_num(t["text"]) and normalize_num(t["text"]) != gt_norm and len(normalize_num(t["text"])) >= 3
            ]
            if other_nums:
                wrong_field_val = random.choice(other_nums)
                benchmark.append({
                    "case_id": f"{sid}_wrong_field",
                    "sample_id": sid,
                    "question": item["question"],
                    "field_type": "AMOUNT",
                    "ground_truth": gt,
                    "claim": wrong_field_val,
                    "expected_verdict": "CONFLICT",
                    "error_type": "wrong_field_association",
                    "source": "perturbed_wrong_field"
                })
                counts["CONFLICT"] += 1

        # 4. Controlled INSUFFICIENT_EVIDENCE (unanswerable / missing field on receipt)
        if int(sid.split("_")[1]) % 4 == 0:
            benchmark.append({
                "case_id": f"{sid}_missing",
                "sample_id": sid,
                "question": "What is the customer GST number?",
                "field_type": "IDENTIFIER",
                "ground_truth": "N/A",
                "claim": "29ABCDE1234F1Z5",
                "expected_verdict": "INSUFFICIENT_EVIDENCE",
                "error_type": "missing_evidence",
                "source": "perturbed_unanswerable"
            })
            counts["INSUFFICIENT_EVIDENCE"] += 1

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(benchmark, f, indent=2, ensure_ascii=False)

    print(f"SUCCESS: Created {len(benchmark)} verification test cases at {out_path}")
    print("Label distribution:", counts)


if __name__ == "__main__":
    build_benchmark()