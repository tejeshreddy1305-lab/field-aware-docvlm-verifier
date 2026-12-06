import math
import os
import re
from itertools import combinations
import cv2
import numpy as np
from dateutil import parser as date_parser
from rapidfuzz import fuzz


def normalize_num(text):
    return re.sub(r"[^\d]", "", str(text))


def dist(c1, c2):
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


def detect_field_type(question, claim=""):
    q = question.lower()
    if any(k in q for k in ["total", "amount", "price", "cost", "sum", "subtotal", "tax", "balance", "paid"]):
        return "AMOUNT"
    if any(k in q for k in ["date", "day", "month", "year", "due on", "issued"]):
        return "DATE"
    if any(k in q for k in ["gst", "gstin", "invoice no", "po ", "po#", "id", "number", "tax id", "receipt no", "ref"]):
        return "IDENTIFIER"
    if any(k in q for k in ["row", "column", "table", "qty", "quantity", "unit price", "rate"]):
        return "TABLE_CELL"
    return "FIELD_ASSOCIATION"


def compute_visual_score(image_path, bbox):
    """OpenCV visual signal: checks crop readability (contrast/ink density) inside the evidence region."""
    if not image_path or not bbox or not os.path.exists(image_path):
        return 0.85  # Neutral visual prior when image crop is unavailable
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.85
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.50
    crop = img[y1:y2, x1:x2]
    # Measure contrast (std dev) and edge sharpness (Laplacian variance)
    contrast = float(np.std(crop)) / 64.0
    sharpness = float(cv2.Laplacian(crop, cv2.CV_64F).var()) / 250.0
    score = 0.5 * min(1.0, contrast) + 0.5 * min(1.0, sharpness)
    return round(max(0.30, min(1.0, score)), 4)


def check_line_item_sum(claim_val, all_nums):
    """Numerical cross-check: tests whether a subset of printed line items sums to the claimed total."""
    candidates = [n for n in all_nums if 0 < n < claim_val]
    # Keep up to 12 unique/top candidates for fast millisecond subset checking
    candidates = candidates[:12]
    for r in range(2, min(6, len(candidates) + 1)):
        for combo in combinations(candidates, r):
            if sum(combo) == claim_val:
                return True
    return False


def try_parse_date(text):
    text = str(text).strip()
    if len(re.sub(r"[^\d]", "", text)) < 4:
        return None
    try:
        dt = date_parser.parse(text, fuzzy=True, dayfirst=True)
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return None


# 1. BASELINE 1: Raw VLM (No Verification)
def verify_raw_vlm(case, ocr_data, image_path=None):
    return {
        "verdict": "SUPPORTED",
        "confidence": 0.90,
        "evidence_bbox": None,
        "evidence_text": "",
        "field_type": detect_field_type(case["question"], case.get("claim", "")),
        "failure_reason": "none",
        "signal_scores": {"ocr": 0.0, "layout": 0.0, "visual": 0.0, "numeric_structural": 0.0}
    }


# 2. BASELINE 2: OCR-Only Verification
def verify_ocr_only(case, ocr_data, image_path=None):
    claim = str(case["claim"]).strip()
    claim_num = normalize_num(claim)
    tokens = ocr_data.get("tokens", [])

    best_score = 0.0
    best_tok = None

    for t in tokens:
        t_text = t["text"]
        t_num = normalize_num(t_text)
        if claim_num and t_num and claim_num == t_num and len(claim_num) >= 2:
            score = 1.0
        else:
            score = fuzz.ratio(claim.lower(), t_text.lower()) / 100.0

        if score > best_score:
            best_score = score
            best_tok = t

    bbox = best_tok["bbox"] if best_tok else None
    etext = best_tok["text"] if best_tok else ""
    verdict = "SUPPORTED" if best_score >= 0.85 else "CONFLICT"

    return {
        "verdict": verdict,
        "confidence": round(best_score if verdict == "SUPPORTED" else 1.0 - best_score, 3),
        "evidence_bbox": bbox,
        "evidence_text": etext,
        "field_type": detect_field_type(case["question"], claim),
        "failure_reason": "none" if verdict == "SUPPORTED" else "ocr_mismatch",
        "signal_scores": {"ocr": round(best_score, 3), "layout": 0.0, "visual": 0.0, "numeric_structural": 0.0}
    }


# 3. BASELINE 3: Uniform Evidence Fusion (Equal 25% weights for all 4 signals)
def verify_uniform_fusion(case, ocr_data, image_path=None):
    claim = str(case["claim"]).strip()
    claim_num = normalize_num(claim)
    tokens = ocr_data.get("tokens", [])

    ocr_score = 0.0
    matched_token = None
    for t in tokens:
        t_num = normalize_num(t["text"])
        s = 1.0 if (claim_num and t_num and claim_num == t_num and len(claim_num) >= 2) else (fuzz.ratio(claim.lower(), t["text"].lower()) / 100.0)
        if s > ocr_score:
            ocr_score = s
            matched_token = t

    layout_score = 0.0
    q_words = [w for w in re.findall(r"[a-zA-Z]+", case["question"].lower()) if len(w) > 3]
    if matched_token:
        for t in tokens:
            if any(w in t["text"].lower() for w in q_words):
                d = dist(matched_token["norm_center"], t["norm_center"])
                layout_score = max(layout_score, max(0.0, 1.0 - d * 2.0))

    struct_score = 1.0 if (len(claim) >= 2 and not re.search(r"^[!?.]+$", claim)) else 0.0
    visual_score = compute_visual_score(image_path, matched_token["bbox"]) if matched_token else 0.0

    # Uniform average (0.25 each)
    final_score = (ocr_score + layout_score + visual_score + struct_score) / 4.0
    bbox = matched_token["bbox"] if matched_token else None
    etext = matched_token["text"] if matched_token else ""

    if final_score >= 0.65:
        verdict, reason = "SUPPORTED", "none"
    elif ocr_score < 0.25 and layout_score < 0.25:
        verdict, reason = "INSUFFICIENT_EVIDENCE", "missing_evidence"
    else:
        verdict, reason = "CONFLICT", "uniform_fusion_conflict"

    return {
        "verdict": verdict,
        "confidence": round(final_score if verdict == "SUPPORTED" else 1.0 - final_score, 3),
        "evidence_bbox": bbox,
        "evidence_text": etext,
        "field_type": detect_field_type(case["question"], claim),
        "failure_reason": reason,
        "signal_scores": {
            "ocr": round(ocr_score, 3),
            "layout": round(layout_score, 3),
            "visual": round(visual_score, 3),
            "numeric_structural": round(struct_score, 3)
        }
    }


# 4. PROPOSED: Field-Aware Adaptive Verifier (5 Field Types × 4 Evidence Signals + Ablation Support)
def verify_field_aware(
    case,
    ocr_data,
    image_path=None,
    use_ocr=True,
    use_layout=True,
    use_visual=True,
    use_numeric=True
):
    claim = str(case["claim"]).strip()
    field_type = case.get("field_type") or detect_field_type(case["question"], claim)
    tokens = ocr_data.get("tokens", [])

    def weighted_fuse(scores, weights):
        active_w = {}
        if use_ocr: active_w["ocr"] = weights["ocr"]
        if use_layout: active_w["layout"] = weights["layout"]
        if use_visual: active_w["visual"] = weights["visual"]
        if use_numeric: active_w["numeric_structural"] = weights["numeric_structural"]
        total_w = sum(active_w.values())
        if total_w == 0:
            return 0.5
        return sum(scores[k] * (w / total_w) for k, w in active_w.items())

    if not tokens:
        return {
            "verdict": "INSUFFICIENT_EVIDENCE",
            "confidence": 0.95,
            "evidence_bbox": None,
            "evidence_text": "",
            "field_type": field_type,
            "failure_reason": "no_ocr_tokens",
            "signal_scores": {"ocr": 0.0, "layout": 0.0, "visual": 0.0, "numeric_structural": 0.0}
        }

    # =========================================================================
    # FIELD 1: IDENTIFIER (GST, Invoice No, PO, Tax ID) -> OCR + Structural
    # =========================================================================
    if field_type == "IDENTIFIER":
        id_keywords = ["gst", "gstin", "tax id", "invoice", "inv", "po ", "order", "ref", "receipt no", "bill no"]
        anchor_tokens = [t for t in tokens if any(k in t["text"].lower() for k in id_keywords)]

        if use_layout and not anchor_tokens:
            return {
                "verdict": "INSUFFICIENT_EVIDENCE",
                "confidence": 0.92,
                "evidence_bbox": None,
                "evidence_text": "",
                "field_type": field_type,
                "failure_reason": "missing_field_label",
                "signal_scores": {"ocr": 0.0, "layout": 0.0, "visual": 0.0, "numeric_structural": 0.0}
            }

        best_tok = max(tokens, key=lambda t: fuzz.ratio(claim.lower(), t["text"].lower()))
        ocr_score = fuzz.ratio(claim.lower(), best_tok["text"].lower()) / 100.0
        # Structural check: valid alphanumeric identifier pattern
        struct_score = 1.0 if re.match(r"^[A-Za-z0-9\-/#]{4,25}$", claim) else 0.2
        layout_score = 0.0
        if anchor_tokens:
            min_d = min(dist(best_tok["norm_center"], a["norm_center"]) for a in anchor_tokens)
            layout_score = max(0.0, 1.0 - min_d * 2.5)
        visual_score = compute_visual_score(image_path, best_tok["bbox"])

        signals = {"ocr": round(ocr_score, 3), "layout": round(layout_score, 3), "visual": round(visual_score, 3), "numeric_structural": round(struct_score, 3)}
        score = weighted_fuse(signals, {"ocr": 0.45, "layout": 0.20, "visual": 0.05, "numeric_structural": 0.30})

        if score >= 0.78 and ocr_score >= 0.85:
            return {"verdict": "SUPPORTED", "confidence": round(min(0.99, score), 3), "evidence_bbox": best_tok["bbox"], "evidence_text": best_tok["text"], "field_type": field_type, "failure_reason": "none", "signal_scores": signals}
        return {"verdict": "CONFLICT", "confidence": round(min(0.99, 1.0 - score + 0.15), 3), "evidence_bbox": best_tok["bbox"], "evidence_text": best_tok["text"], "field_type": field_type, "failure_reason": "identifier_mismatch", "signal_scores": signals}

    # =========================================================================
    # FIELD 2: AMOUNT / TOTAL -> Numerical + OCR + Layout
    # =========================================================================
    if field_type == "AMOUNT":
        claim_num = normalize_num(claim)
        if use_numeric and (not claim_num or re.search(r"[^\d.,\s$₹€£RpRP-]", claim)):
            return {
                "verdict": "CONFLICT",
                "confidence": 0.96,
                "evidence_bbox": None,
                "evidence_text": "",
                "field_type": field_type,
                "failure_reason": "invalid_numeric_format",
                "signal_scores": {"ocr": 0.0, "layout": 0.0, "visual": 0.0, "numeric_structural": 0.0}
            }

        claim_val = int(claim_num) if claim_num else 0
        exact_matches = [t for t in tokens if normalize_num(t["text"]) == claim_num and claim_num != ""]

        if use_ocr and not exact_matches:
            return {
                "verdict": "CONFLICT",
                "confidence": 0.91,
                "evidence_bbox": None,
                "evidence_text": "",
                "field_type": field_type,
                "failure_reason": "numerical_mismatch",
                "signal_scores": {"ocr": 0.0, "layout": 0.0, "visual": 0.0, "numeric_structural": 0.1}
            }

        total_keywords = ["total", "grand", "amount", "due", "net", "ttl", "jumlah", "bayar", "subtotal"]
        total_anchors = [t for t in tokens if any(k in t["text"].lower() for k in total_keywords)]

        all_nums = []
        for t in tokens:
            n = normalize_num(t["text"])
            if n and 2 <= len(n) <= 8:
                all_nums.append(int(n))

        best_match = exact_matches[0] if exact_matches else tokens[0]
        layout_support = 0.0

        if total_anchors and exact_matches:
            for m in exact_matches:
                for a in total_anchors:
                    dy = abs(m["norm_center"][1] - a["norm_center"][1])
                    dx = abs(m["norm_center"][0] - a["norm_center"][0])
                    if dy < 0.045 and dx < 0.65:
                        s = max(0.0, 1.0 - (dy * 10.0))
                        if s > layout_support:
                            layout_support = s
                            best_match = m
        elif exact_matches:
            for m in exact_matches:
                if m["norm_center"][1] >= 0.45:
                    layout_support = 0.70
                    best_match = m

        sorted_unique = sorted(set(all_nums), reverse=True)
        sum_verified = check_line_item_sum(claim_val, all_nums)
        is_top_amount = (claim_val in sorted_unique[:2])
        numeric_score = 1.0 if (sum_verified or is_top_amount) else 0.25

        ocr_score = best_match["confidence"] if exact_matches else 0.0
        visual_score = compute_visual_score(image_path, best_match["bbox"])

        signals = {
            "ocr": round(ocr_score, 3),
            "layout": round(layout_support, 3),
            "visual": round(visual_score, 3),
            "numeric_structural": round(numeric_score, 3)
        }
        adaptive_score = weighted_fuse(signals, {"ocr": 0.30, "layout": 0.38, "visual": 0.07, "numeric_structural": 0.25})

        if adaptive_score >= 0.68:
            return {
                "verdict": "SUPPORTED",
                "confidence": round(min(0.99, adaptive_score), 3),
                "evidence_bbox": best_match["bbox"],
                "evidence_text": best_match["text"],
                "field_type": field_type,
                "failure_reason": "none",
                "signal_scores": signals
            }
        reason = "wrong_field_association" if (use_layout and layout_support < 0.4) else "numerical_rank_conflict"
        return {
            "verdict": "CONFLICT",
            "confidence": round(min(0.99, 1.0 - adaptive_score + 0.25), 3),
            "evidence_bbox": best_match["bbox"],
            "evidence_text": best_match["text"],
            "field_type": field_type,
            "failure_reason": reason,
            "signal_scores": signals
        }

    # =========================================================================
    # FIELD 3: DATE -> OCR + Date Normalization + Layout Label Proximity
    # =========================================================================
    if field_type == "DATE":
        claim_date = try_parse_date(claim)
        if use_numeric and not claim_date:
            return {
                "verdict": "CONFLICT",
                "confidence": 0.93,
                "evidence_bbox": None,
                "evidence_text": "",
                "field_type": field_type,
                "failure_reason": "invalid_date_format",
                "signal_scores": {"ocr": 0.0, "layout": 0.0, "visual": 0.0, "numeric_structural": 0.0}
            }

        date_matches = []
        for t in tokens:
            parsed = try_parse_date(t["text"])
            if parsed and parsed == claim_date:
                date_matches.append(t)

        if not date_matches:
            # Check if any date exists on the page at all
            any_date = any(try_parse_date(t["text"]) is not None for t in tokens)
            verdict = "CONFLICT" if any_date else "INSUFFICIENT_EVIDENCE"
            reason = "date_value_mismatch" if any_date else "missing_date_evidence"
            return {
                "verdict": verdict,
                "confidence": 0.90,
                "evidence_bbox": None,
                "evidence_text": "",
                "field_type": field_type,
                "failure_reason": reason,
                "signal_scores": {"ocr": 0.0, "layout": 0.0, "visual": 0.0, "numeric_structural": 0.5}
            }

        # Check spatial proximity to specific date label (e.g., "due date" vs "invoice date")
        q_lower = case["question"].lower()
        target_labels = ["due"] if "due" in q_lower else (["invoice", "order", "date", "dt"] if "invoice" in q_lower else ["date", "dt", "time"])
        anchors = [t for t in tokens if any(lbl in t["text"].lower() for lbl in target_labels)]

        best_match = date_matches[0]
        layout_score = 0.75 if not anchors else 0.0
        if anchors:
            for m in date_matches:
                for a in anchors:
                    d = dist(m["norm_center"], a["norm_center"])
                    if d < 0.35:
                        s = max(0.0, 1.0 - d * 2.0)
                        if s > layout_score:
                            layout_score = s
                            best_match = m

        visual_score = compute_visual_score(image_path, best_match["bbox"])
        signals = {"ocr": round(best_match["confidence"], 3), "layout": round(layout_score, 3), "visual": round(visual_score, 3), "numeric_structural": 1.0}
        score = weighted_fuse(signals, {"ocr": 0.35, "layout": 0.40, "visual": 0.05, "numeric_structural": 0.20})

        if score >= 0.70:
            return {"verdict": "SUPPORTED", "confidence": round(min(0.99, score), 3), "evidence_bbox": best_match["bbox"], "evidence_text": best_match["text"], "field_type": field_type, "failure_reason": "none", "signal_scores": signals}
        return {"verdict": "CONFLICT", "confidence": round(min(0.99, 1.0 - score + 0.2), 3), "evidence_bbox": best_match["bbox"], "evidence_text": best_match["text"], "field_type": field_type, "failure_reason": "wrong_date_label_association", "signal_scores": signals}

    # =========================================================================
    # FIELD 4 & 5: TABLE_CELL & FIELD_ASSOCIATION -> Layout + OCR + Visual
    # =========================================================================
    best_tok = max(tokens, key=lambda t: fuzz.partial_ratio(claim.lower(), t["text"].lower()))
    ocr_score = fuzz.partial_ratio(claim.lower(), best_tok["text"].lower()) / 100.0

    if ocr_score < 0.65:
        return {
            "verdict": "CONFLICT",
            "confidence": round(1.0 - ocr_score, 3),
            "evidence_bbox": None,
            "evidence_text": "",
            "field_type": field_type,
            "failure_reason": "ocr_text_not_found",
            "signal_scores": {"ocr": round(ocr_score, 3), "layout": 0.0, "visual": 0.0, "numeric_structural": 0.0}
        }

    # Check row/column alignment with question keywords
    q_words = [w for w in re.findall(r"[a-zA-Z]{3,}", case["question"].lower()) if w not in {"what", "the", "this", "from", "with", "value", "document", "receipt", "form"}]
    anchors = [t for t in tokens if any(w in t["text"].lower() for w in q_words)]
    layout_score = 0.0
    if anchors:
        for a in anchors:
            dy = abs(best_tok["norm_center"][1] - a["norm_center"][1])
            dx = abs(best_tok["norm_center"][0] - a["norm_center"][0])
            # Same row (small dy) or same column (small dx)
            if dy < 0.05 or dx < 0.12:
                layout_score = max(layout_score, max(0.0, 1.0 - min(dy, dx) * 6.0))
    else:
        layout_score = 0.65

    visual_score = compute_visual_score(image_path, best_tok["bbox"])
    signals = {"ocr": round(ocr_score, 3), "layout": round(layout_score, 3), "visual": round(visual_score, 3), "numeric_structural": 0.85}
    score = weighted_fuse(signals, {"ocr": 0.35, "layout": 0.45, "visual": 0.10, "numeric_structural": 0.10})

    if score >= 0.70:
        return {"verdict": "SUPPORTED", "confidence": round(min(0.99, score), 3), "evidence_bbox": best_tok["bbox"], "evidence_text": best_tok["text"], "field_type": field_type, "failure_reason": "none", "signal_scores": signals}
    return {"verdict": "CONFLICT", "confidence": round(min(0.99, 1.0 - score + 0.2), 3), "evidence_bbox": best_tok["bbox"], "evidence_text": best_tok["text"], "field_type": field_type, "failure_reason": "wrong_field_or_cell_association", "signal_scores": signals}