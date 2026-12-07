import json
import os
import pickle
import random
import re
import sys
import time
import numpy as np
from datasets import load_dataset
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath("."))
from src.evidence.ocr_layout import OCRLayoutExtractor
from src.verifier.feature_extractor import FEATURE_NAMES, extract_evidence_features, try_parse_date
from src.verifier.verifiers import verify_raw_vlm, verify_ocr_only, verify_uniform_fusion, verify_field_aware

LABELS = ["SUPPORTED", "CONFLICT", "INSUFFICIENT_EVIDENCE"]
LABEL_TO_ID = {lbl: i for i, lbl in enumerate(LABELS)}
ID_TO_LABEL = {i: lbl for i, lbl in enumerate(LABELS)}


def compute_ece(y_true, y_pred, confidences, n_bins=5):
    correct = np.array([1 if yt == yp else 0 for yt, yp in zip(y_true, y_pred)])
    confs = np.array(confidences)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            ece += (np.sum(mask) / len(confs)) * abs(np.mean(correct[mask]) - np.mean(confs[mask]))
    return round(float(ece), 4)


def ingest_funsd_forms(extractor, max_docs=45):
    """Downloads real FUNSD scanned forms & extracts RapidOCR + Layout evidence."""
    os.makedirs("data/raw/funsd", exist_ok=True)
    cache_path = "data/processed/funsd_ocr_evidence.json"
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("Downloading FUNSD scanned forms dataset (nielsr/funsd-layoutlmv3)...")
    ds = load_dataset("nielsr/funsd-layoutlmv3", split="test")
    ocr_db = {}
    for idx in range(min(max_docs, len(ds))):
        sid = f"funsd_{idx:04d}"
        img_path = f"data/raw/funsd/{sid}.png"
        ds[idx]["image"].convert("RGB").save(img_path)
        ev = extractor.extract(img_path)
        ev["domain"] = "FUNSD_FORM"
        ev["image_path"] = img_path
        ocr_db[sid] = ev

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(ocr_db, f, indent=2)
    print(f"Cached OCR + Layout for {len(ocr_db)} FUNSD forms.")
    return ocr_db


def ingest_sroie_invoices(extractor, max_docs=45):
    """Downloads real SROIE scanned receipts/invoices & extracts RapidOCR + Layout evidence."""
    os.makedirs("data/raw/sroie", exist_ok=True)
    cache_path = "data/processed/sroie_ocr_evidence.json"
    if os.path.exists(cache_path):
        with open(cache_path, "r", encoding="utf-8") as f:
            return json.load(f)

    print("Downloading SROIE scanned invoices dataset (jsdnrs/ICDAR2019-SROIE)...")
    ds = load_dataset("jsdnrs/ICDAR2019-SROIE", split="test")
    ocr_db = {}
    for idx in range(min(max_docs, len(ds))):
        sid = f"sroie_{idx:04d}"
        img_path = f"data/raw/sroie/{sid}.png"
        ds[idx]["image"].convert("RGB").save(img_path)
        ev = extractor.extract(img_path)
        ev["domain"] = "SROIE_INVOICE"
        ev["image_path"] = img_path
        ocr_db[sid] = ev

    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(ocr_db, f, indent=2)
    print(f"Cached OCR + Layout for {len(ocr_db)} SROIE invoices.")
    return ocr_db


def build_cases_from_domain(ocr_db, domain_name, target_cases=200):
    """Builds balanced SUPPORTED, CONFLICT, and INSUFFICIENT_EVIDENCE cases across all 5 field types."""
    random.seed(42)
    cases = []
    sids = sorted(ocr_db.keys())

    for sid in sids:
        if len(cases) >= target_cases:
            break
        ev = ocr_db[sid]
        tokens = ev.get("tokens", [])
        img_path = ev.get("image_path") or f"data/raw/cord/{sid}.png"
        if len(tokens) < 4:
            continue

        # 1. AMOUNT (Valid top number vs Wrong-field number vs Hallucinated number)
        num_toks = [t for t in tokens if len(re.sub(r"[^\d]", "", t["text"])) >= 3]
        if num_toks:
            sorted_nums = sorted(num_toks, key=lambda t: int(re.sub(r"[^\d]", "", t["text"])[:8]), reverse=True)
            top_tok = sorted_nums[0]
            cases.append({
                "case_id": f"{sid}_amt_ok",
                "sample_id": sid,
                "domain": domain_name,
                "image_path": img_path,
                "question": "What is the total amount?",
                "claim": top_tok["text"],
                "field_type": "AMOUNT",
                "expected_verdict": "SUPPORTED",
            })
            # Perturbed fake amount
            fake_val = str(int(re.sub(r"[^\d]", "", top_tok["text"])[:7]) + 4370)
            cases.append({
                "case_id": f"{sid}_amt_bad",
                "sample_id": sid,
                "domain": domain_name,
                "image_path": img_path,
                "question": "What is the total amount?",
                "claim": fake_val,
                "field_type": "AMOUNT",
                "expected_verdict": "CONFLICT",
            })

        # 2. DATE (Valid date vs Hallucinated date vs Missing due date)
        date_toks = [t for t in tokens if try_parse_date(t["text"]) is not None]
        if date_toks:
            cases.append({
                "case_id": f"{sid}_dt_ok",
                "sample_id": sid,
                "domain": domain_name,
                "image_path": img_path,
                "question": "What is the document date?",
                "claim": date_toks[0]["text"],
                "field_type": "DATE",
                "expected_verdict": "SUPPORTED",
            })
            cases.append({
                "case_id": f"{sid}_dt_bad",
                "sample_id": sid,
                "domain": domain_name,
                "image_path": img_path,
                "question": "What is the document date?",
                "claim": "28/11/2029",
                "field_type": "DATE",
                "expected_verdict": "CONFLICT",
            })
        else:
            cases.append({
                "case_id": f"{sid}_dt_miss",
                "sample_id": sid,
                "domain": domain_name,
                "image_path": img_path,
                "question": "What is the payment due date?",
                "claim": "12/09/2026",
                "field_type": "DATE",
                "expected_verdict": "INSUFFICIENT_EVIDENCE",
            })

        # 3. IDENTIFIER (Unanswerable GST/Tax ID trap vs Valid alphanumeric code)
        id_toks = [t for t in tokens if re.match(r"^[A-Z0-9\-/]{5,20}$", t["text"]) and any(c.isdigit() for c in t["text"])]
        if id_toks:
            cases.append({
                "case_id": f"{sid}_id_ok",
                "sample_id": sid,
                "domain": domain_name,
                "image_path": img_path,
                "question": "What is the reference or invoice ID?",
                "claim": id_toks[0]["text"],
                "field_type": "IDENTIFIER",
                "expected_verdict": "SUPPORTED",
            })
        else:
            cases.append({
                "case_id": f"{sid}_id_miss",
                "sample_id": sid,
                "domain": domain_name,
                "image_path": img_path,
                "question": "What is the customer GSTIN tax ID?",
                "claim": "29AAACR5055K1Z7",
                "field_type": "IDENTIFIER",
                "expected_verdict": "INSUFFICIENT_EVIDENCE",
            })

        # 4. TABLE_CELL & FIELD_ASSOCIATION
        alpha_toks = [t for t in tokens if len(re.findall(r"[A-Za-z]", t["text"])) >= 4]
        if len(alpha_toks) >= 2:
            mid_tok = alpha_toks[len(alpha_toks) // 2]
            cases.append({
                "case_id": f"{sid}_tbl_ok",
                "sample_id": sid,
                "domain": domain_name,
                "image_path": img_path,
                "question": f"What is the item entry in the row for {mid_tok['text'].split()[0]}?",
                "claim": mid_tok["text"],
                "field_type": "TABLE_CELL",
                "expected_verdict": "SUPPORTED",
            })
            cases.append({
                "case_id": f"{sid}_assoc_bad",
                "sample_id": sid,
                "domain": domain_name,
                "image_path": img_path,
                "question": "What is the issuing organization or vendor name?",
                "claim": "Meridian Global Holdings Corp",
                "field_type": "FIELD_ASSOCIATION",
                "expected_verdict": "CONFLICT",
            })

    return cases[:target_cases]


def main():
    extractor = OCRLayoutExtractor()

    # Load all 3 domains
    with open("data/processed/cord_ocr_evidence.json", "r", encoding="utf-8") as f:
        cord_db = json.load(f)
    for sid, ev in cord_db.items():
        ev["domain"] = "CORD_RECEIPT"
        ev["image_path"] = f"data/raw/cord/{sid}.png"

    sroie_db = ingest_sroie_invoices(extractor, max_docs=45)
    funsd_db = ingest_funsd_forms(extractor, max_docs=45)

    all_ocr = {**cord_db, **sroie_db, **funsd_db}

    # Build 600-case stratified multi-domain benchmark
    cord_cases = build_cases_from_domain(cord_db, "CORD_RECEIPT", target_cases=200)
    sroie_cases = build_cases_from_domain(sroie_db, "SROIE_INVOICE", target_cases=200)
    funsd_cases = build_cases_from_domain(funsd_db, "FUNSD_FORM", target_cases=200)
    all_cases = cord_cases + sroie_cases + funsd_cases

    os.makedirs("data/processed", exist_ok=True)
    with open("data/processed/multidomain_600_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(all_cases, f, indent=2)

    print(f"\nBuilt Multi-Domain Benchmark: {len(all_cases)} cases "
          f"(CORD={len(cord_cases)}, SROIE={len(sroie_cases)}, FUNSD={len(funsd_cases)})")

    # Extract 21-dim feature matrix
    X, y, domains = [], [], []
    for c in all_cases:
        vec, _ = extract_evidence_features(c, all_ocr[c["sample_id"]], image_path=c["image_path"])
        X.append(vec)
        y.append(LABEL_TO_ID[c["expected_verdict"]])
        domains.append(c["domain"])

    X = np.array(X)
    y = np.array(y)
    domains = np.array(domains)

    # 1. Evaluate Baselines on all 600 cases
    baseline_summary = {}
    for name, fn in [
        ("Raw VLM (No Verifier)", verify_raw_vlm),
        ("OCR-Only Verifier", verify_ocr_only),
        ("Uniform Evidence Fusion", verify_uniform_fusion),
        ("Heuristic Field-Aware", verify_field_aware),
    ]:
        yt_list, yp_list, conf_list = [], [], []
        t0 = time.time()
        for c in all_cases:
            out = fn(c, all_ocr[c["sample_id"]], image_path=c["image_path"])
            yt_list.append(c["expected_verdict"])
            yp_list.append(out["verdict"])
            conf_list.append(out["confidence"])
        lat = round(((time.time() - t0) * 1000) / len(all_cases), 3)
        bin_t = [0 if v == "SUPPORTED" else 1 for v in yt_list]
        bin_p = [0 if v == "SUPPORTED" else 1 for v in yp_list]
        baseline_summary[name] = {
            "accuracy": round(accuracy_score(yt_list, yp_list) * 100, 2),
            "hallucination_f1": round(f1_score(bin_t, bin_p, zero_division=0) * 100, 2),
            "ece": compute_ece(yt_list, yp_list, conf_list),
            "avg_latency_ms": lat,
        }

    # 2. Train & Cross-Validate Learned ML Meta-Verifier (5-Fold Stratified CV)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y), dtype=int)
    oof_confs = np.zeros(len(y), dtype=float)

    t0 = time.time()
    for tr_idx, va_idx in skf.split(X, y):
        clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")
        clf.fit(X[tr_idx], y[tr_idx])
        probs = clf.predict_proba(X[va_idx])
        oof_preds[va_idx] = np.argmax(probs, axis=1)
        oof_confs[va_idx] = np.max(probs, axis=1)
    ml_lat = round(((time.time() - t0) * 1000) / len(all_cases), 3)

    yt_ml = [ID_TO_LABEL[i] for i in y]
    yp_ml = [ID_TO_LABEL[i] for i in oof_preds]
    bin_t_ml = [0 if v == "SUPPORTED" else 1 for v in yt_ml]
    bin_p_ml = [0 if v == "SUPPORTED" else 1 for v in yp_ml]

    baseline_summary["Trained ML Meta-Verifier (Ours)"] = {
        "accuracy": round(accuracy_score(yt_ml, yp_ml) * 100, 2),
        "hallucination_f1": round(f1_score(bin_t_ml, bin_p_ml, zero_division=0) * 100, 2),
        "ece": compute_ece(yt_ml, yp_ml, oof_confs),
        "avg_latency_ms": ml_lat,
    }

    # 3. Zero-Shot Cross-Domain Transfer (Train ONLY on CORD Receipts -> Test Unseen on SROIE Invoices & FUNSD Forms)
    cord_mask = domains == "CORD_RECEIPT"
    zs_clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")
    zs_clf.fit(X[cord_mask], y[cord_mask])

    cross_domain = {}
    for dom in ["CORD_RECEIPT", "SROIE_INVOICE", "FUNSD_FORM"]:
        d_mask = domains == dom
        d_preds = oof_preds[d_mask] if dom == "CORD_RECEIPT" else zs_clf.predict(X[d_mask])
        d_acc = round(accuracy_score(y[d_mask], d_preds) * 100, 2)
        cross_domain[dom] = {
            "mode": "5-Fold In-Domain CV" if dom == "CORD_RECEIPT" else "Zero-Shot Cross-Domain Transfer",
            "samples": int(np.sum(d_mask)),
            "accuracy": d_acc,
        }

    # 4. Fit Final Production Model & Extract Feature Importances
    final_model = RandomForestClassifier(n_estimators=250, max_depth=10, random_state=42, class_weight="balanced")
    final_model.fit(X, y)
    os.makedirs("models", exist_ok=True)
    with open("models/trained_meta_verifier.pkl", "wb") as f:
        pickle.dump({"model": final_model, "labels": LABELS, "feature_names": FEATURE_NAMES}, f)

    importances = sorted(
        zip(FEATURE_NAMES, [round(float(v), 4) for v in final_model.feature_importances_]),
        key=lambda x: x[1],
        reverse=True,
    )

    print("\n" + "=" * 92)
    print(f"1. MULTI-DOMAIN BENCHMARK ({len(all_cases)} CASES: CORD + SROIE + FUNSD)")
    print(f"{'Method':<32} | {'Accuracy':>8} | {'Halluc F1':>9} | {'ECE':>7} | {'Latency':>9}")
    print("-" * 92)
    for name, m in baseline_summary.items():
        print(f"{name:<32} | {m['accuracy']:>7.2f}% | {m['hallucination_f1']:>8.2f}% | {m['ece']:>7.4f} | {m['avg_latency_ms']:>6.3f} ms")

    print("\n" + "=" * 82)
    print("2. ZERO-SHOT CROSS-DOMAIN GENERALIZATION (TRAINED ONLY ON RECEIPTS)")
    for dom, stats in cross_domain.items():
        print(f"  {dom:<16} | {stats['mode']:<32} | N={stats['samples']:<3} | Acc={stats['accuracy']:>6.2f}%")

    print("\n3. TOP 8 LEARNED EVIDENCE FEATURES (FEATURE IMPORTANCE)")
    for fname, imp in importances[:8]:
        print(f"  {fname:<25}: {imp:.4f}")
    print("=" * 82)

    report = {
        "total_cases": len(all_cases),
        "baselines": baseline_summary,
        "cross_domain_transfer": cross_domain,
        "feature_importances": dict(importances),
        "confusion_matrix": confusion_matrix(y, oof_preds).tolist(),
        "labels": LABELS,
    }
    with open("results/multidomain_research_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSUCCESS: Saved trained model to models/trained_meta_verifier.pkl & report to results/multidomain_research_report.json\n")


if __name__ == "__main__":
    main()