import math
import os
import re
from itertools import combinations
import cv2
import numpy as np
from dateutil import parser as date_parser
from rapidfuzz import fuzz

FIELD_TYPES = ["AMOUNT", "DATE", "IDENTIFIER", "TABLE_CELL", "FIELD_ASSOCIATION"]

FEATURE_NAMES = [
    # Field one-hot encoding (5)
    "is_amount",
    "is_date",
    "is_identifier",
    "is_table_cell",
    "is_field_assoc",
    # OCR / Text features (4)
    "ocr_exact_num_match",
    "ocr_best_fuzzy",
    "ocr_partial_fuzzy",
    "ocr_token_conf",
    # Spatial Layout features (5)
    "anchor_present",
    "anchor_min_dist",
    "anchor_dy",
    "anchor_dx",
    "norm_y_pos",
    # OpenCV Visual Clarity features (3)
    "vis_contrast",
    "vis_sharpness",
    "vis_ink_density",
    # Numerical & Structural Consistency features (4)
    "num_subset_sum_match",
    "num_top2_rank",
    "date_exact_match",
    "regex_format_valid",
]


def normalize_num(text):
    return re.sub(r"[^\d]", "", str(text))


def clean_amount_str(text):
    return re.sub(r"[₹$€£:,]|\b(rs|inr|rp|usd)\b", "", str(text), flags=re.IGNORECASE).strip()


def dist(c1, c2):
    return math.hypot(c1[0] - c2[0], c1[1] - c2[1])


def try_parse_date(text):
    text = str(text).strip()
    if len(re.sub(r"[^\d]", "", text)) < 4:
        return None
    try:
        dt = date_parser.parse(text, fuzzy=True, dayfirst=True)
        # If it is a pure time string (contains AM/PM or HH:MM without a date), normalize HH:MM
        if re.search(r"\d{1,2}:\d{2}", text) and not re.search(r"[/\-]|(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)", text, re.IGNORECASE):
            return dt.strftime("%H:%M")
        return dt.strftime("%Y-%m-%d")
    except Exception:
        return None


def extract_time_signature(text):
    """Extracts normalized HH:MM 24-hour signature if a timestamp is present."""
    m = re.search(r"(\d{1,2}):(\d{2})(?::\d{2})?\s*(am|pm)?", str(text), flags=re.IGNORECASE)
    if not m:
        return None
    hh = int(m.group(1))
    mm = int(m.group(2))
    ampm = (m.group(3) or "").lower()
    if ampm == "pm" and hh < 12:
        hh += 12
    elif ampm == "am" and hh == 12:
        hh = 0
    return f"{hh:02d}:{mm:02d}"


def detect_field_type(question, claim=""):
    q = question.lower()
    if any(k in q for k in ["total", "amount", "price", "cost", "sum", "subtotal", "tax", "balance", "paid", "fee"]):
        return "AMOUNT"
    if any(k in q for k in ["date", "time", "timestamp", "day", "month", "year", "due on", "issued"]):
        return "DATE"
    if any(k in q for k in ["gst", "gstin", "invoice no", "po ", "po#", "id", "number", "tax id", "receipt no", "ref", "code"]):
        return "IDENTIFIER"
    if any(k in q for k in ["row", "column", "table", "qty", "quantity", "unit price", "rate", "item"]):
        return "TABLE_CELL"
    return "FIELD_ASSOCIATION"


def extract_visual_features(image_path, bbox):
    if not image_path or not bbox or not os.path.exists(image_path):
        return 0.75, 0.75, 0.25
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return 0.75, 0.75, 0.25
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    if x2 <= x1 or y2 <= y1:
        return 0.30, 0.30, 0.10
    crop = img[y1:y2, x1:x2]
    contrast = min(1.0, float(np.std(crop)) / 64.0)
    sharpness = min(1.0, float(cv2.Laplacian(crop, cv2.CV_64F).var()) / 250.0)
    ink_density = float(np.mean(crop < 160))
    return round(contrast, 4), round(sharpness, 4), round(ink_density, 4)


def check_subset_sum(claim_val, all_nums):
    if claim_val <= 0:
        return 0.0
    candidates = [n for n in all_nums if 0 < n < claim_val][:12]
    for r in range(2, min(6, len(candidates) + 1)):
        for combo in combinations(candidates, r):
            if sum(combo) == claim_val:
                return 1.0
    return 0.0


def get_field_anchors(field_type, question, tokens):
    q_words = [
        w for w in re.findall(r"[a-zA-Z]{3,}", question.lower())
        if w not in {"what", "the", "this", "from", "with", "value", "document", "receipt", "form", "invoice"}
    ]
    if field_type == "AMOUNT":
        kws = ["total", "grand", "amount", "due", "net", "ttl", "jumlah", "bayar", "subtotal", "tax", "fee", "paid"]
    elif field_type == "DATE":
        kws = ["date", "dt", "due", "issued", "time", "timestamp", "day"]
    elif field_type == "IDENTIFIER":
        kws = ["gst", "gstin", "tax id", "invoice", "inv", "po", "order", "ref", "receipt", "bill", "no", "id"]
    else:
        kws = q_words if q_words else ["name", "company", "store", "address"]

    anchors = [t for t in tokens if any(k in t["text"].lower() for k in kws)]
    if not anchors and q_words:
        anchors = [t for t in tokens if any(w in t["text"].lower() for w in q_words)]
    return anchors


def extract_evidence_features(case, ocr_data, image_path=None):
    claim = str(case.get("claim", "")).strip()
    question = str(case.get("question", "")).strip()
    field_type = case.get("field_type") or detect_field_type(question, claim)
    tokens = ocr_data.get("tokens", [])

    ft_onehot = [1.0 if field_type == ft else 0.0 for ft in FIELD_TYPES]

    if not tokens or not claim:
        return np.array(ft_onehot + [0.0] * 16, dtype=np.float32), None

    claim_num = normalize_num(claim)
    claim_date = try_parse_date(claim) if field_type == "DATE" else None
    claim_time = extract_time_signature(claim) if field_type == "DATE" else None
    anchors = get_field_anchors(field_type, question, tokens)

    best_tok = None
    best_score = -1.0
    exact_num_match = 0.0
    date_exact_match = 0.0

    for t in tokens:
        t_text = t["text"]
        t_num = normalize_num(t_text)
        num_hit = 1.0 if (claim_num and t_num and claim_num == t_num and len(claim_num) >= 2) else 0.0
        date_hit = 0.0
        if field_type == "DATE":
            t_date = try_parse_date(t_text)
            t_time = extract_time_signature(t_text)
            if (claim_date and t_date and t_date == claim_date) or (claim_time and t_time and t_time == claim_time):
                date_hit = 1.0

        c_cmp = clean_amount_str(claim) if field_type == "AMOUNT" else claim
        t_cmp = clean_amount_str(t_text) if field_type == "AMOUNT" else t_text
        f_ratio = fuzz.ratio(c_cmp.lower(), t_cmp.lower()) / 100.0
        p_ratio = fuzz.partial_ratio(c_cmp.lower(), t_cmp.lower()) / 100.0

        # Anchor proximity tie-breaker so body fields beat top-margin print headers
        prox_bonus = 0.0
        if anchors:
            min_d = min(dist(t["norm_center"], a["norm_center"]) for a in anchors)
            prox_bonus = max(0.0, 0.15 * (1.0 - min(1.0, min_d)))

        composite = max(num_hit, date_hit, 0.7 * f_ratio + 0.3 * p_ratio) + prox_bonus

        if composite > best_score:
            best_score = composite
            best_tok = t
            exact_num_match = num_hit
            date_exact_match = date_hit

    if best_tok:
        c_cmp = clean_amount_str(claim) if field_type == "AMOUNT" else claim
        t_cmp = clean_amount_str(best_tok["text"]) if field_type == "AMOUNT" else best_tok["text"]
        best_fuzzy = max(date_exact_match, fuzz.ratio(c_cmp.lower(), t_cmp.lower()) / 100.0)
        partial_fuzzy = max(date_exact_match, fuzz.partial_ratio(c_cmp.lower(), t_cmp.lower()) / 100.0)
        tok_conf = float(best_tok.get("confidence", 0.0))
    else:
        best_fuzzy, partial_fuzzy, tok_conf = 0.0, 0.0, 0.0

    # Spatial layout features relative to field anchors
    anchor_present = 1.0 if anchors else 0.0
    if best_tok and anchors:
        dists = [dist(best_tok["norm_center"], a["norm_center"]) for a in anchors]
        min_idx = int(np.argmin(dists))
        anchor_min_dist = min(1.0, float(dists[min_idx]))
        anchor_dy = min(1.0, abs(best_tok["norm_center"][1] - anchors[min_idx]["norm_center"][1]))
        anchor_dx = min(1.0, abs(best_tok["norm_center"][0] - anchors[min_idx]["norm_center"][0]))
    else:
        anchor_min_dist = 1.0
        anchor_dy = 1.0
        anchor_dx = 1.0

    norm_y_pos = float(best_tok["norm_center"][1]) if best_tok else 0.5

    # Visual features from OpenCV crop
    vis_contrast, vis_sharpness, vis_ink = extract_visual_features(
        image_path, best_tok["bbox"] if best_tok else None
    )

    # Monetary numbers only (exclude 4-digit calendar years 1990-2035 and long IDs)
    all_nums = []
    for t in tokens:
        t_clean = clean_amount_str(t["text"])
        if re.fullmatch(r"[\d.,\s]+", t_clean):
            n = normalize_num(t_clean)
            if n and 2 <= len(n) <= 8:
                val = int(n)
                if not (len(n) == 4 and 1990 <= val <= 2035):
                    all_nums.append(val)
    sorted_unique = sorted(set(all_nums), reverse=True)

    claim_val = int(claim_num) if claim_num else 0
    subset_sum_match = check_subset_sum(claim_val, all_nums) if field_type == "AMOUNT" else 0.0

    same_row_anchor = (anchor_present > 0.5 and anchor_dy <= 0.03 and anchor_min_dist <= 0.35)
    top2_rank = 1.0 if (claim_val > 0 and (claim_val in sorted_unique[:2] or same_row_anchor)) else 0.0

    if field_type == "AMOUNT":
        regex_valid = 1.0 if (claim_num and not re.search(r"[^\d.,\s$₹€£RpRP:-]", claim)) else 0.0
    elif field_type == "DATE":
        regex_valid = 1.0 if (claim_date is not None or claim_time is not None) else 0.0
    elif field_type == "IDENTIFIER":
        regex_valid = 1.0 if re.match(r"^[A-Za-z0-9\-/#:.]{3,28}$", claim) else 0.0
    else:
        regex_valid = 1.0 if len(claim) >= 2 else 0.0

    vec = np.array(
        ft_onehot
        + [
            exact_num_match,
            best_fuzzy,
            partial_fuzzy,
            tok_conf,
            anchor_present,
            anchor_min_dist,
            anchor_dy,
            anchor_dx,
            norm_y_pos,
            vis_contrast,
            vis_sharpness,
            vis_ink,
            subset_sum_match,
            top2_rank,
            date_exact_match,
            regex_valid,
        ],
        dtype=np.float32,
    )
    return vec, best_tok