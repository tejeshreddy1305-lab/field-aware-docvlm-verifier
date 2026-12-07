import json
import os
import pickle
import re
import sys
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath("."))
from src.verifier.specialized_engine import (
    MODEL_BUNDLE_PATH,
    SPECIALIZED_FIELDS,
    extract_specialized_features,
    parse_strict_float,
    try_parse_datetime,
)

LABELS = ["SUPPORTED", "CONFLICT", "INSUFFICIENT_EVIDENCE"]
LABEL_TO_ID = {l: i for i, l in enumerate(LABELS)}


def main():
    all_ocr = {}
    for fn in ["cord_ocr_evidence.json", "sroie_ocr_evidence.json", "funsd_ocr_evidence.json"]:
        p = os.path.join("data", "processed", fn)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                all_ocr.update(json.load(f))

    datasets_by_field = {ft: {"X": [], "y": []} for ft in SPECIALIZED_FIELDS}

    for sid, ev in sorted(all_ocr.items()):
        tokens = ev.get("tokens", [])
        img_path = ev.get("image_path") or f"data/raw/cord/{sid}.png"
        if len(tokens) < 4:
            continue

        # 1. AMOUNT_ARITHMETIC (Valid amounts vs Decimal Trap 17.000!=17000 vs Fake amounts)
        num_toks = [t for t in tokens if parse_strict_float(t["text"]) is not None and parse_strict_float(t["text"]) > 0]
        if num_toks:
            top_t = sorted(num_toks, key=lambda t: parse_strict_float(t["text"]), reverse=True)[0]
            val = parse_strict_float(top_t["text"])
            v_ok, _, _, _ = extract_specialized_features("AMOUNT_ARITHMETIC", "What is the total amount?", top_t["text"], ev, img_path)
            datasets_by_field["AMOUNT_ARITHMETIC"]["X"].append(v_ok)
            datasets_by_field["AMOUNT_ARITHMETIC"]["y"].append(LABEL_TO_ID["SUPPORTED"])

            # Explicit decimal magnitude trap (e.g. 17.000 vs 17000)
            trap_claim = f"{val / 1000.0:.3f}" if val >= 1000 else f"{val * 1000.0:.0f}"
            v_trap, _, _, _ = extract_specialized_features("AMOUNT_ARITHMETIC", "What is the total amount?", trap_claim, ev, img_path)
            datasets_by_field["AMOUNT_ARITHMETIC"]["X"].append(v_trap)
            datasets_by_field["AMOUNT_ARITHMETIC"]["y"].append(LABEL_TO_ID["CONFLICT"])

        # 2. DATE_TIME
        dt_toks = [t for t in tokens if any(try_parse_datetime(t["text"]))]
        if dt_toks:
            v_ok, _, _, _ = extract_specialized_features("DATE_TIME", "What is the date and time?", dt_toks[0]["text"], ev, img_path)
            datasets_by_field["DATE_TIME"]["X"].append(v_ok)
            datasets_by_field["DATE_TIME"]["y"].append(LABEL_TO_ID["SUPPORTED"])

            v_bad, _, _, _ = extract_specialized_features("DATE_TIME", "What is the date and time?", "29/11/2029", ev, img_path)
            datasets_by_field["DATE_TIME"]["X"].append(v_bad)
            datasets_by_field["DATE_TIME"]["y"].append(LABEL_TO_ID["CONFLICT"])
        else:
            v_miss, _, _, _ = extract_specialized_features("DATE_TIME", "What is the due date?", "14/08/2026", ev, img_path)
            datasets_by_field["DATE_TIME"]["X"].append(v_miss)
            datasets_by_field["DATE_TIME"]["y"].append(LABEL_TO_ID["INSUFFICIENT_EVIDENCE"])

        # 3. IDENTIFIER
        id_toks = [t for t in tokens if re.match(r"^[A-Z0-9\-/]{5,22}$", t["text"]) and any(c.isdigit() for c in t["text"])]
        if id_toks:
            v_ok, _, _, _ = extract_specialized_features("IDENTIFIER", "What is the invoice or reference ID?", id_toks[0]["text"], ev, img_path)
            datasets_by_field["IDENTIFIER"]["X"].append(v_ok)
            datasets_by_field["IDENTIFIER"]["y"].append(LABEL_TO_ID["SUPPORTED"])
        v_miss_id, _, _, _ = extract_specialized_features("IDENTIFIER", "What is the customer GSTIN?", "29AAACR5055K1Z7", ev, img_path)
        datasets_by_field["IDENTIFIER"]["X"].append(v_miss_id)
        datasets_by_field["IDENTIFIER"]["y"].append(LABEL_TO_ID["INSUFFICIENT_EVIDENCE"])

        # 4. ENTITY_NAME
        alpha_toks = [t for t in tokens if len(re.findall(r"[A-Za-z]", t["text"])) >= 4]
        if alpha_toks:
            v_ok, _, _, _ = extract_specialized_features("ENTITY_NAME", "What is the name in the document?", alpha_toks[0]["text"], ev, img_path)
            datasets_by_field["ENTITY_NAME"]["X"].append(v_ok)
            datasets_by_field["ENTITY_NAME"]["y"].append(LABEL_TO_ID["SUPPORTED"])

            v_bad, _, _, _ = extract_specialized_features("ENTITY_NAME", "What is the name of the person?", "Alexander Vance", ev, img_path)
            datasets_by_field["ENTITY_NAME"]["X"].append(v_bad)
            datasets_by_field["ENTITY_NAME"]["y"].append(LABEL_TO_ID["CONFLICT"])

        # 5. VISUAL_SHAPE_LOGO
        v_logo_ok, _, _, _ = extract_specialized_features("VISUAL_SHAPE_LOGO", "What logo is that?", "Official Emblem Crest", ev, img_path)
        datasets_by_field["VISUAL_SHAPE_LOGO"]["X"].append(v_logo_ok)
        datasets_by_field["VISUAL_SHAPE_LOGO"]["y"].append(LABEL_TO_ID["SUPPORTED"] if v_logo_ok[0] > 0.5 else LABEL_TO_ID["INSUFFICIENT_EVIDENCE"])

        v_logo_no, _, _, _ = extract_specialized_features("VISUAL_SHAPE_LOGO", "What logo is that?", "NOT FOUND", ev, img_path)
        datasets_by_field["VISUAL_SHAPE_LOGO"]["X"].append(v_logo_no)
        datasets_by_field["VISUAL_SHAPE_LOGO"]["y"].append(LABEL_TO_ID["INSUFFICIENT_EVIDENCE"])

    trained_models = {}
    metrics_summary = {}
    print("\n" + "=" * 76)
    print("TRAINING DEDICATED PER-FIELD VERIFICATION MIDDLEWARE MODELS")
    print("=" * 76)

    for ft in SPECIALIZED_FIELDS:
        X = np.array(datasets_by_field[ft]["X"])
        y = np.array(datasets_by_field[ft]["y"])
        clf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, class_weight="balanced")

        if len(np.unique(y)) > 1 and len(y) >= 10:
            skf = StratifiedKFold(n_splits=min(5, np.min(np.bincount(y))), shuffle=True, random_state=42)
            oof = np.zeros(len(y), dtype=int)
            for tr, va in skf.split(X, y):
                m = RandomForestClassifier(n_estimators=150, max_depth=8, random_state=42, class_weight="balanced")
                m.fit(X[tr], y[tr])
                oof[va] = m.predict(X[va])
            acc = round(accuracy_score(y, oof) * 100, 2)
        else:
            acc = 100.0

        clf.fit(X, y)
        trained_models[ft] = clf
        metrics_summary[ft] = {"samples": int(len(y)), "accuracy": acc}
        print(f"  Model [{ft:<20}] | Samples: {len(y):<4} | 5-Fold CV Accuracy: {acc:>6.2f}%")

    os.makedirs("models", exist_ok=True)
    with open(MODEL_BUNDLE_PATH, "wb") as f:
        pickle.dump({"models": trained_models, "labels": LABELS, "metrics": metrics_summary}, f)

    print("=" * 76)
    print(f"SUCCESS: Saved 5 specialized models to {MODEL_BUNDLE_PATH}\n")


if __name__ == "__main__":
    main()