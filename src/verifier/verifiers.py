import math
import re
from rapidfuzz import fuzz


def normalize_num(text):
    return re.sub(r"[^\d]", "", str(text))


def dist(c1, c2):
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


def detect_field_type(question, claim):
    q = question.lower()
    if any(k in q for k in ["total", "amount", "price", "cost", "sum", "subtotal"]):
        return "AMOUNT"
    if any(k in q for k in ["gst", "invoice no", "po ", "id", "number", "tax id"]):
        return "IDENTIFIER"
    if any(k in q for k in ["date", "day", "month", "year"]):
        return "DATE"
    return "GENERAL"


# 1. BASELINE 1: Raw VLM (Always assumes VLM is right)
def verify_raw_vlm(case, ocr_data):
    return {
        "verdict": "SUPPORTED",
        "confidence": 0.90,
        "evidence_bbox": None,
        "failure_reason": "none"
    }


# 2. BASELINE 2: OCR-Only Verification (Checks if claim text appears anywhere in OCR)
def verify_ocr_only(case, ocr_data):
    claim = str(case["claim"]).strip()
    claim_num = normalize_num(claim)
    tokens = ocr_data.get("tokens", [])

    best_score = 0.0
    best_box = None

    for t in tokens:
        t_text = t["text"]
        t_num = normalize_num(t_text)
        if claim_num and t_num and claim_num == t_num:
            score = 1.0
        else:
            score = fuzz.ratio(claim.lower(), t_text.lower()) / 100.0

        if score > best_score:
            best_score = score
            best_box = t["bbox"]

    if best_score >= 0.85:
        return {"verdict": "SUPPORTED", "confidence": round(best_score, 3), "evidence_bbox": best_box, "failure_reason": "none"}
    return {"verdict": "CONFLICT", "confidence": round(1.0 - best_score, 3), "evidence_bbox": best_box, "failure_reason": "ocr_mismatch"}


# 3. BASELINE 3: Uniform Evidence Fusion (Equal weights for OCR + Layout + Structural)
def verify_uniform_fusion(case, ocr_data):
    claim = str(case["claim"]).strip()
    claim_num = normalize_num(claim)
    tokens = ocr_data.get("tokens", [])

    # Signal A: OCR match
    ocr_score = 0.0
    matched_token = None
    for t in tokens:
        t_num = normalize_num(t["text"])
        s = 1.0 if (claim_num and t_num and claim_num == t_num) else (fuzz.ratio(claim.lower(), t["text"].lower()) / 100.0)
        if s > ocr_score:
            ocr_score = s
            matched_token = t

    # Signal B: Layout proximity to any keyword from question
    layout_score = 0.0
    q_words = [w for w in re.findall(r"[a-zA-Z]+", case["question"].lower()) if len(w) > 3]
    if matched_token:
        for t in tokens:
            if any(w in t["text"].lower() for w in q_words):
                d = dist(matched_token["norm_center"], t["norm_center"])
                layout_score = max(layout_score, max(0.0, 1.0 - d * 2.0))

    # Signal C: Basic format/numeric validity
    struct_score = 1.0 if (len(claim_num) >= 2 and not re.search(r"^[!?.]+$", claim)) else 0.0

    # Uniform average (1/3 each)
    final_score = (ocr_score + layout_score + struct_score) / 3.0
    bbox = matched_token["bbox"] if matched_token else None

    if final_score >= 0.65:
        return {"verdict": "SUPPORTED", "confidence": round(final_score, 3), "evidence_bbox": bbox, "failure_reason": "none"}
    elif ocr_score < 0.2 and layout_score < 0.2:
        return {"verdict": "INSUFFICIENT_EVIDENCE", "confidence": round(1.0 - final_score, 3), "evidence_bbox": None, "failure_reason": "missing_evidence"}
    return {"verdict": "CONFLICT", "confidence": round(1.0 - final_score, 3), "evidence_bbox": bbox, "failure_reason": "uniform_fusion_conflict"}


# 4. PROPOSED: Field-Aware Adaptive Verification
def verify_field_aware(case, ocr_data):
    claim = str(case["claim"]).strip()
    field_type = detect_field_type(case["question"], claim)
    tokens = ocr_data.get("tokens", [])

    if not tokens:
        return {"verdict": "INSUFFICIENT_EVIDENCE", "confidence": 0.95, "evidence_bbox": None, "failure_reason": "no_ocr_tokens"}

    # --- FIELD TYPE 1: IDENTIFIER (e.g., GST, Invoice No, PO) ---
    if field_type == "IDENTIFIER":
        id_keywords = ["gst", "gstin", "tax id", "invoice", "inv", "po ", "order no"]
        label_found = any(any(k in t["text"].lower() for k in id_keywords) for t in tokens)

        if not label_found:
            return {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "confidence": 0.92,
                "evidence_bbox": None,
                "failure_reason": "missing_field_label"
            }

        # Strict character match if label exists
        best_match = max((fuzz.ratio(claim.lower(), t["text"].lower()) / 100.0 for t in tokens), default=0.0)
        if best_match >= 0.90:
            return {"verdict": "SUPPORTED", "confidence": round(best_match, 3), "evidence_bbox": None, "failure_reason": "none"}
        return {"verdict": "CONFLICT", "confidence": round(1.0 - best_match, 3), "evidence_bbox": None, "failure_reason": "identifier_mismatch"}

    # --- FIELD TYPE 2: AMOUNT / TOTAL ---
    if field_type == "AMOUNT":
        claim_num = normalize_num(claim)
        # Catch garbage/non-numeric VLM hallucinations immediately (like '!!!!!!!!')
        if not claim_num or re.search(r"[^\d.,\s$₹€£RpRP-]", claim):
            return {"verdict": "CONFLICT", "confidence": 0.96, "evidence_bbox": None, "failure_reason": "invalid_numeric_format"}

        claim_val = int(claim_num)

        # Find all OCR tokens that match the claimed number
        exact_matches = [t for t in tokens if normalize_num(t["text"]) == claim_num]
        if not exact_matches:
            return {"verdict": "CONFLICT", "confidence": 0.91, "evidence_bbox": None, "failure_reason": "numerical_mismatch"}

        # Layout/Spatial Check: Find 'TOTAL' anchor labels on the receipt
        total_keywords = ["total", "grand", "amount", "due", "net", "ttl", "jumlah", "bayar"]
        total_anchors = [t for t in tokens if any(k in t["text"].lower() for k in total_keywords)]

        # Numerical Context Check: Check if claimed value is among the largest amounts (totals are usually >= line items)
        all_nums = []
        for t in tokens:
            n = normalize_num(t["text"])
            if n and 2 <= len(n) <= 8:
                all_nums.append(int(n))
        max_receipt_num = max(all_nums) if all_nums else claim_val

        best_match = exact_matches[0]
        layout_support = 0.0

        if total_anchors:
            # Check if any matching token sits on the same horizontal line (small dy) as a TOTAL label
            for m in exact_matches:
                for a in total_anchors:
                    dy = abs(m["norm_center"][1] - a["norm_center"][1])
                    dx = abs(m["norm_center"][0] - a["norm_center"][0])
                    if dy < 0.045 and dx < 0.65:
                        score = max(0.0, 1.0 - (dy * 10.0))
                        if score > layout_support:
                            layout_support = score
                            best_match = m
        else:
            # If no explicit 'TOTAL' word was OCR'd, check if the number is in the lower half of the receipt
            for m in exact_matches:
                if m["norm_center"][1] >= 0.45:
                    layout_support = 0.70
                    best_match = m

        # Numerical rank score: is it the largest or second-largest amount (allowing for Cash Tendered > Total)?
        sorted_unique = sorted(set(all_nums), reverse=True)
        is_top_amount = (claim_val in sorted_unique[:2])
        numeric_score = 1.0 if is_top_amount else 0.25

        # Field-Aware Adaptive Weights for AMOUNT: 0.35 OCR + 0.40 Layout + 0.25 Numerical
        adaptive_score = (0.35 * best_match["confidence"]) + (0.40 * layout_support) + (0.25 * numeric_score)

        if adaptive_score >= 0.68:
            return {
                "verdict": "SUPPORTED",
                "confidence": round(min(0.99, adaptive_score), 3),
                "evidence_bbox": best_match["bbox"],
                "failure_reason": "none"
            }
        else:
            reason = "wrong_field_association" if layout_support < 0.4 else "numerical_rank_conflict"
            return {
                "verdict": "CONFLICT",
                "confidence": round(min(0.99, 1.0 - adaptive_score + 0.25), 3),
                "evidence_bbox": best_match["bbox"],
                "failure_reason": reason
            }

    return verify_uniform_fusion(case, ocr_data)