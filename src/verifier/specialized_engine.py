import math
import os
import pickle
import re
from itertools import combinations
import cv2
import numpy as np
from dateutil import parser as date_parser
from rapidfuzz import fuzz

SPECIALIZED_FIELDS = [
    "AMOUNT_ARITHMETIC",
    "DATE_TIME",
    "IDENTIFIER",
    "ENTITY_NAME",
    "VISUAL_SHAPE_LOGO",
]

MODEL_BUNDLE_PATH = os.path.join("models", "specialized_field_verifiers.pkl")
_MODEL_CACHE = None


def load_specialized_models():
    global _MODEL_CACHE
    if _MODEL_CACHE is None and os.path.exists(MODEL_BUNDLE_PATH):
        with open(MODEL_BUNDLE_PATH, "rb") as f:
            _MODEL_CACHE = pickle.load(f)
    return _MODEL_CACHE


def strip_key_prefix(text):
    """Extracts the value portion if OCR merged 'Label : Value' into one token."""
    s = str(text).strip()
    if ":" in s:
        parts = s.split(":", 1)
        if len(parts[1].strip()) >= 2:
            return parts[1].strip()
    return s


def parse_strict_float(text):
    """
    Strictly parses numeric values without confusing 17.000 (17.0) with 17000 (17000.0).
    """
    s = re.sub(r"[₹$€£:\s]|\b(rs|inr|rp|usd|eur)\b", "", str(text), flags=re.IGNORECASE).strip()
    if not s or not re.search(r"\d", s):
        return None
    if re.search(r"[A-Za-z/]", s):
        return None
    if "," in s and "." in s:
        s = s.replace(",", "")
    elif "," in s:
        parts = s.split(",")
        if len(parts[-1]) == 2:
            s = s.replace(",", ".")
        else:
            s = s.replace(",", "")
    try:
        return float(s)
    except ValueError:
        return None


def try_parse_datetime(text):
    s = str(text).strip()
    if len(re.sub(r"[^\d]", "", s)) < 3:
        return None, None
    time_m = re.search(r"(\d{1,2}):(\d{2})(?::\d{2})?\s*(am|pm)?", s, flags=re.IGNORECASE)
    time_sig = None
    if time_m:
        hh, mm = int(time_m.group(1)), int(time_m.group(2))
        ap = (time_m.group(3) or "").lower()
        if ap == "pm" and hh < 12:
            hh += 12
        elif ap == "am" and hh == 12:
            hh = 0
        time_sig = f"{hh:02d}:{mm:02d}"
    try:
        dt = date_parser.parse(s, fuzzy=True, dayfirst=True)
        has_date = bool(re.search(r"[/\-]|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)|\b20\d{2}\b", s, re.IGNORECASE))
        date_sig = dt.strftime("%Y-%m-%d") if has_date else None
        return date_sig, time_sig
    except Exception:
        return None, time_sig


def analyze_document_structure(image_path, ocr_tokens):
    if not image_path or not os.path.exists(image_path):
        return {"edges_density": 0.05, "h_lines": 0, "v_lines": 0, "logo_boxes": []}

    img = cv2.imread(image_path)
    if img is None:
        return {"edges_density": 0.05, "h_lines": 0, "v_lines": 0, "logo_boxes": []}

    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 60, 160)
    edges_density = round(float(np.mean(edges > 0)), 4)

    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 12), 1))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(25, h // 12)))
    h_lines_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, h_kernel)
    v_lines_img = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, v_kernel)
    h_cnt, _ = cv2.findContours(h_lines_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    v_cnt, _ = cv2.findContours(v_lines_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    kernel_blob = cv2.getStructuringElement(cv2.MORPH_RECT, (15, 15))
    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel_blob)
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    logo_boxes = []
    for cnt in contours:
        x, y, bw, bh = cv2.boundingRect(cnt)
        area_ratio = (bw * bh) / float(w * h)
        aspect = bw / float(max(1, bh))
        if 0.004 <= area_ratio <= 0.14 and 0.45 <= aspect <= 2.4 and bh >= 32 and bw >= 32:
            box = [x, y, x + bw, y + bh]
            overlapping_chars = sum(
                len(t["text"]) for t in ocr_tokens
                if t["bbox"][0] >= x - 10 and t["bbox"][2] <= x + bw + 10
                and t["bbox"][1] >= y - 10 and t["bbox"][3] <= y + bh + 10
            )
            if overlapping_chars <= 22:
                logo_boxes.append(box)

    logo_boxes.sort(key=lambda b: b[1])
    return {
        "edges_density": edges_density,
        "h_lines": len(h_cnt),
        "v_lines": len(v_cnt),
        "logo_boxes": logo_boxes[:5],
    }


def route_query_intent(question):
    q = question.lower().strip()
    split_name = ("first name" in q and "last name" in q) or ("separate" in q and "name" in q)

    if any(k in q for k in ["logo", "emblem", "symbol", "stamp", "seal", "icon", "crest", "shape"]):
        return "VISUAL_SHAPE_LOGO", split_name
    if any(k in q for k in ["total", "amount", "price", "cost", "sum", "subtotal", "tax", "balance", "paid", "fee", "calculate", "add", "difference"]):
        return "AMOUNT_ARITHMETIC", split_name
    if any(k in q for k in ["date", "time", "timestamp", "day", "month", "year", "due", "issued"]):
        return "DATE_TIME", split_name
    if any(k in q for k in ["gst", "gstin", "invoice no", "po ", "id", "number", "reg", "registration", "receipt no", "ref", "code", "mobile", "phone", "transaction"]):
        return "IDENTIFIER", split_name
    return "ENTITY_NAME", split_name


def evaluate_arithmetic_consistency(claim_val, ocr_tokens):
    if claim_val is None or claim_val <= 0:
        return 0.0, ""
    doc_vals = []
    for t in ocr_tokens:
        v = parse_strict_float(t["text"])
        if v is not None and 0 < v < claim_val and not (1990 <= v <= 2035 and v.is_integer()):
            doc_vals.append(round(v, 2))
    doc_vals = doc_vals[:12]
    for r in range(2, min(6, len(doc_vals) + 1)):
        for combo in combinations(doc_vals, r):
            if abs(sum(combo) - claim_val) < 0.05:
                expr = " + ".join(f"{x:g}" for x in combo) + f" = {claim_val:g}"
                return 1.0, expr
    return 0.0, ""


def extract_specialized_features(field_type, question, claim, ocr_data, image_path=None, struct_info=None):
    tokens = ocr_data.get("tokens", [])
    if struct_info is None:
        struct_info = analyze_document_structure(image_path, tokens)

    if field_type == "VISUAL_SHAPE_LOGO":
        logo_boxes = struct_info.get("logo_boxes", [])
        has_logo = 1.0 if logo_boxes else 0.0
        best_box = logo_boxes[0] if logo_boxes else None
        text_support = 0.0
        for t in tokens:
            r = fuzz.partial_ratio(claim.lower(), t["text"].lower()) / 100.0
            if r > text_support:
                text_support = r
        not_found = 1.0 if "not found" in claim.lower() else 0.0
        conf_signal = 0.92 if (has_logo > 0.5 and not not_found and len(claim) >= 3) else 0.15
        vec = np.array([
            has_logo, text_support, struct_info["edges_density"],
            min(1.0, struct_info["h_lines"] / 10.0), conf_signal,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
        ], dtype=np.float32)
        return vec, best_box, ("Detected Visual Emblem/Logo Region" if best_box else ""), ""

    if not tokens or not claim:
        return np.zeros(14, dtype=np.float32), None, "", ""

    claim_clean = strip_key_prefix(claim)
    claim_float = parse_strict_float(claim_clean)
    claim_date, claim_time = try_parse_datetime(claim_clean) if field_type == "DATE_TIME" else (None, None)

    q_words = [
        w for w in re.findall(r"[a-zA-Z]{3,}", question.lower())
        if w not in {"what", "the", "this", "from", "with", "value", "document", "receipt", "invoice", "person", "separately"}
    ]
    if field_type == "AMOUNT_ARITHMETIC":
        kws = ["total", "grand", "amount", "due", "net", "subtotal", "tax", "fee", "paid", "balance"]
    elif field_type == "DATE_TIME":
        kws = ["date", "time", "timestamp", "due", "issued", "day"]
    elif field_type == "IDENTIFIER":
        kws = ["gst", "gstin", "invoice", "reg", "registration", "receipt", "ref", "id", "no", "mobile", "phone", "code", "transaction"]
    else:
        kws = q_words + ["dear", "name", "mr", "ms", "mrs", "customer", "vendor", "company", "to"]

    anchors = [t for t in tokens if any(k in t["text"].lower() for k in kws)]

    best_tok = None
    best_score = -1.0
    strict_num_match = 0.0
    strict_dt_match = 0.0

    for t in tokens:
        t_text = t["text"]
        t_val_text = strip_key_prefix(t_text)
        t_float = parse_strict_float(t_val_text)

        num_hit = 0.0
        if claim_float is not None and t_float is not None:
            if abs(claim_float - t_float) < 1e-3:
                num_hit = 1.0
            else:
                num_hit = -0.5

        dt_hit = 0.0
        if field_type == "DATE_TIME":
            t_date, t_time = try_parse_datetime(t_val_text)
            if (claim_date and t_date and claim_date == t_date) or (claim_time and t_time and claim_time == t_time):
                dt_hit = 1.0

        f_ratio = max(
            fuzz.ratio(claim_clean.lower(), t_text.lower()) / 100.0,
            fuzz.ratio(claim_clean.lower(), t_val_text.lower()) / 100.0,
        )
        p_ratio = fuzz.partial_ratio(claim_clean.lower(), t_text.lower()) / 100.0

        if claim_float is not None:
            text_sim = max(0.0, num_hit)
        else:
            text_sim = max(dt_hit, 0.70 * f_ratio + 0.30 * p_ratio)

        prox_bonus = 0.0
        if anchors:
            min_d = min(math.hypot(t["norm_center"][0] - a["norm_center"][0], t["norm_center"][1] - a["norm_center"][1]) for a in anchors)
            prox_bonus = max(0.0, 0.12 * (1.0 - min(1.0, min_d)))

        score = text_sim + prox_bonus
        if score > best_score:
            best_score = score
            best_tok = t
            strict_num_match = max(0.0, num_hit)
            strict_dt_match = dt_hit

    if best_tok:
        t_val_best = strip_key_prefix(best_tok["text"])
        f_best = max(
            fuzz.ratio(claim_clean.lower(), best_tok["text"].lower()) / 100.0,
            fuzz.ratio(claim_clean.lower(), t_val_best.lower()) / 100.0,
        )
        p_best = fuzz.partial_ratio(claim_clean.lower(), best_tok["text"].lower()) / 100.0
        tok_conf = float(best_tok.get("confidence", 0.0))
    else:
        f_best, p_best, tok_conf = 0.0, 0.0, 0.0

    if claim_float is not None:
        f_best = strict_num_match
        p_best = strict_num_match

    anchor_present = 1.0 if anchors else 0.0
    if best_tok and anchors:
        dists = [math.hypot(best_tok["norm_center"][0] - a["norm_center"][0], best_tok["norm_center"][1] - a["norm_center"][1]) for a in anchors]
        mi = int(np.argmin(dists))
        a_dist = min(1.0, float(dists[mi]))
        a_dy = min(1.0, abs(best_tok["norm_center"][1] - anchors[mi]["norm_center"][1]))
    else:
        a_dist, a_dy = 1.0, 1.0

    vis_sharp = 0.75
    if image_path and best_tok and os.path.exists(image_path):
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is not None:
            x1, y1, x2, y2 = [max(0, int(v)) for v in best_tok["bbox"]]
            crop = img[y1:y2, x1:x2]
            if crop.size > 0:
                vis_sharp = min(1.0, float(cv2.Laplacian(crop, cv2.CV_64F).var()) / 250.0)

    arith_match, arith_note = evaluate_arithmetic_consistency(claim_float, tokens) if field_type == "AMOUNT_ARITHMETIC" else (0.0, "")

    doc_floats = []
    for t in tokens:
        v = parse_strict_float(t["text"])
        if v is not None and v > 0 and not (1990 <= v <= 2035 and v.is_integer()):
            doc_floats.append(v)
    top_rank = 1.0 if (claim_float is not None and any(abs(claim_float - x) < 1e-3 for x in sorted(set(doc_floats), reverse=True)[:2])) else 0.0
    same_row = 1.0 if (anchor_present > 0.5 and a_dy <= 0.035 and a_dist <= 0.40) else 0.0

    vec = np.array([
        strict_num_match,
        f_best,
        p_best,
        tok_conf,
        anchor_present,
        a_dist,
        a_dy,
        vis_sharp,
        struct_info["edges_density"],
        min(1.0, struct_info["h_lines"] / 10.0),
        arith_match,
        max(top_rank, same_row),
        strict_dt_match,
        1.0 if len(claim_clean) >= 2 else 0.0,
    ], dtype=np.float32)

    valid_hit = (strict_num_match > 0.5) or (strict_dt_match > 0.5) or (f_best >= 0.78) or (p_best >= 0.90)
    return vec, (best_tok["bbox"] if (best_tok and valid_hit) else None), (best_tok["text"] if (best_tok and valid_hit) else ""), arith_note


def format_split_person_name(raw_answer):
    cleaned = re.sub(r"^(dear|mr\.?|ms\.?|mrs\.?|shri|smt\.?)\s+", "", raw_answer.strip(), flags=re.IGNORECASE).strip()
    parts = cleaned.split()
    if len(parts) >= 2:
        first_name = " ".join(parts[:-1])
        last_name = parts[-1]
        return f"First Name: {first_name} | Last Name: {last_name}"
    return cleaned


def verify_with_specialized_middleware(question, raw_claim, ocr_data, image_path=None):
    field_type, split_name = route_query_intent(question)
    tokens = ocr_data.get("tokens", [])
    struct_info = analyze_document_structure(image_path, tokens)

    verify_claim = raw_claim
    display_answer = raw_claim
    if split_name and field_type == "ENTITY_NAME":
        display_answer = format_split_person_name(raw_claim)
        verify_claim = re.sub(r"^(dear|mr\.?|ms\.?|mrs\.?)\s+", "", raw_claim.strip(), flags=re.IGNORECASE).strip()

    vec, bbox, matched_text, arith_note = extract_specialized_features(
        field_type, question, verify_claim, ocr_data, image_path=image_path, struct_info=struct_info
    )

    bundle = load_specialized_models()
    if bundle and field_type in bundle["models"]:
        model = bundle["models"][field_type]
        labels = bundle["labels"]
        probs = model.predict_proba(vec.reshape(1, -1))[0]
        pred_idx = int(np.argmax(probs))
        verdict = labels[pred_idx]
        confidence = round(float(probs[pred_idx]), 4)
    else:
        if field_type == "VISUAL_SHAPE_LOGO":
            verdict = "SUPPORTED" if vec[0] > 0.5 and vec[4] > 0.5 else "INSUFFICIENT_EVIDENCE"
            confidence = 0.93 if verdict == "SUPPORTED" else 0.85
        else:
            verdict = "SUPPORTED" if (vec[0] > 0.5 or vec[1] >= 0.80 or vec[12] > 0.5) else "CONFLICT"
            confidence = 0.92

    # Key-value exact value match override when OCR merged 'Label : Value'
    if field_type in {"IDENTIFIER", "ENTITY_NAME"} and (vec[1] >= 0.88 or (vec[2] >= 0.95 and len(strip_key_prefix(verify_claim)) >= 5)):
        verdict = "SUPPORTED"
        confidence = max(confidence, 0.94)

    claim_float = parse_strict_float(verify_claim)
    if field_type == "AMOUNT_ARITHMETIC" and claim_float is not None and vec[0] < 0.5 and vec[10] < 0.5:
        verdict = "CONFLICT"
        confidence = max(confidence, 0.94)

    ev_strength = float(np.mean([max(vec[0], vec[1], vec[12]), vec[7], 1.0 - min(1.0, vec[5])]))
    trust_score = round((0.75 * confidence + 0.25 * ev_strength) * 100, 1) if verdict == "SUPPORTED" else round((1.0 - confidence) * 100, 1)

    return {
        "answer": display_answer,
        "verdict": verdict,
        "trust_score": trust_score,
        "confidence": round(confidence * 100, 1),
        "field_type": field_type,
        "evidence_text": matched_text,
        "evidence_bbox": bbox,
        "arithmetic_proof": arith_note,
        "structure_summary": f"Edges: {struct_info['edges_density']*100:.1f}% · Lines: {struct_info['h_lines']}H/{struct_info['v_lines']}V · Shapes/Logos: {len(struct_info['logo_boxes'])}",
    }