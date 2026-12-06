import json
import os
import re
import sys
import time
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold

sys.path.append(os.path.abspath("."))
from src.verifier.verifiers import (
    verify_raw_vlm,
    verify_ocr_only,
    verify_uniform_fusion,
    verify_field_aware,
    try_parse_date,
)

LABELS = ["SUPPORTED", "CONFLICT", "INSUFFICIENT_EVIDENCE"]


def compute_ece_and_curve(y_true, y_pred, confidences, n_bins=5):
    correct = np.array([1 if yt == yp else 0 for yt, yp in zip(y_true, y_pred)])
    confs = np.array(confidences)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    curve = []
    for i in range(n_bins):
        mask = (confs > bins[i]) & (confs <= bins[i + 1])
        if np.any(mask):
            avg_conf = float(np.mean(confs[mask]))
            avg_acc = float(np.mean(correct[mask]))
            ece += (np.sum(mask) / len(confs)) * abs(avg_acc - avg_conf)
            curve.append({
                "bin": f"{bins[i]:.1f}-{bins[i+1]:.1f}",
                "mean_confidence": round(avg_conf, 4),
                "empirical_accuracy": round(avg_acc, 4),
                "count": int(np.sum(mask)),
            })
    return round(float(ece), 4), curve


def build_expanded_5field_cases(benchmark, ocr_db):
    """Expands the 144 CORD cases with grounded DATE, TABLE_CELL, and FIELD_ASSOCIATION test cases."""
    expanded = list(benchmark)
    sample_ids = sorted(ocr_db.keys())

    added_date, added_table, added_assoc = 0, 0, 0

    for sid in sample_ids:
        tokens = ocr_db[sid].get("tokens", [])
        if len(tokens) < 4:
            continue

        # 1. DATE cases (grounded + missing/hallucinated date perturbations)
        date_toks = [t for t in tokens if try_parse_date(t["text"]) is not None]
        if date_toks and added_date < 24:
            dt_text = date_toks[0]["text"]
            expanded.append({
                "case_id": f"{sid}_date_valid",
                "sample_id": sid,
                "question": "What is the receipt date?",
                "claim": dt_text,
                "ground_truth": dt_text,
                "field_type": "DATE",
                "expected_verdict": "SUPPORTED",
                "source": "grounded_date",
            })
            expanded.append({
                "case_id": f"{sid}_date_halluc",
                "sample_id": sid,
                "question": "What is the receipt date?",
                "claim": "19/04/2029",
                "ground_truth": dt_text,
                "field_type": "DATE",
                "expected_verdict": "CONFLICT",
                "source": "perturbed_date",
            })
            added_date += 2
        elif not date_toks and added_date < 24:
            expanded.append({
                "case_id": f"{sid}_date_missing",
                "sample_id": sid,
                "question": "What is the invoice due date?",
                "claim": "15/08/2026",
                "ground_truth": "NONE",
                "field_type": "DATE",
                "expected_verdict": "INSUFFICIENT_EVIDENCE",
                "source": "unanswerable_date",
            })
            added_date += 1

        # 2. TABLE_CELL cases (row-aligned item/qty/price vs hallucinated cell)
        alpha_toks = [t for t in tokens if len(re.findall(r"[A-Za-z]", t["text"])) >= 4]
        if alpha_toks and added_table < 24:
            target = alpha_toks[len(alpha_toks) // 2]
            expanded.append({
                "case_id": f"{sid}_table_valid",
                "sample_id": sid,
                "question": f"What is the item in the table row for {target['text'].split()[0]}?",
                "claim": target["text"],
                "ground_truth": target["text"],
                "field_type": "TABLE_CELL",
                "expected_verdict": "SUPPORTED",
                "source": "grounded_table",
            })
            expanded.append({
                "case_id": f"{sid}_table_halluc",
                "sample_id": sid,
                "question": f"What is the unit price in the table row for {target['text'].split()[0]}?",
                "claim": "999,999",
                "ground_truth": target["text"],
                "field_type": "TABLE_CELL",
                "expected_verdict": "CONFLICT",
                "source": "perturbed_table",
            })
            added_table += 2

        # 3. FIELD_ASSOCIATION cases (merchant/header text vs fabricated vendor)
        if alpha_toks and added_assoc < 24:
            header = alpha_toks[0]
            expanded.append({
                "case_id": f"{sid}_assoc_valid",
                "sample_id": sid,
                "question": "What is the merchant or store name on the receipt?",
                "claim": header["text"],
                "ground_truth": header["text"],
                "field_type": "FIELD_ASSOCIATION",
                "expected_verdict": "SUPPORTED",
                "source": "grounded_assoc",
            })
            expanded.append({
                "case_id": f"{sid}_assoc_halluc",
                "sample_id": sid,
                "question": "What is the merchant or store name on the receipt?",
                "claim": "Apex Global Logistics Ltd",
                "ground_truth": header["text"],
                "field_type": "FIELD_ASSOCIATION",
                "expected_verdict": "CONFLICT",
                "source": "perturbed_assoc",
            })
            added_assoc += 2

    return expanded


def evaluate_fn(benchmark, ocr_db, fn, **kwargs):
    y_true, y_pred, confs = [], [], []
    per_field = {}
    signal_matrix = []
    start = time.time()

    for case in benchmark:
        sid = case["sample_id"]
        img_path = os.path.join("data", "raw", "cord", f"{sid}.png")
        ocr_data = ocr_db.get(sid, {})
        out = fn(case, ocr_data, image_path=img_path, **kwargs)

        yt = case["expected_verdict"]
        yp = out["verdict"]
        y_true.append(yt)
        y_pred.append(yp)
        confs.append(out["confidence"])

        sig = out.get("signal_scores", {})
        signal_matrix.append([
            sig.get("ocr", 0.0),
            sig.get("layout", 0.0),
            sig.get("visual", 0.0),
            sig.get("numeric_structural", 0.0),
        ])

        ft = case.get("field_type", "UNKNOWN")
        per_field.setdefault(ft, {"y_true": [], "y_pred": []})
        per_field[ft]["y_true"].append(yt)
        per_field[ft]["y_pred"].append(yp)

    avg_latency_ms = round(((time.time() - start) * 1000) / len(benchmark), 3)
    acc = round(accuracy_score(y_true, y_pred) * 100, 2)

    bin_true = [0 if y == "SUPPORTED" else 1 for y in y_true]
    bin_pred = [0 if y == "SUPPORTED" else 1 for y in y_pred]
    prec = round(precision_score(bin_true, bin_pred, zero_division=0) * 100, 2)
    rec = round(recall_score(bin_true, bin_pred, zero_division=0) * 100, 2)
    f1 = round(f1_score(bin_true, bin_pred, zero_division=0) * 100, 2)

    supported_idx = [i for i, y in enumerate(y_true) if y == "SUPPORTED"]
    false_rejects = sum(1 for i in supported_idx if y_pred[i] != "SUPPORTED")
    frr = round((false_rejects / len(supported_idx)) * 100, 2) if supported_idx else 0.0

    ece, curve = compute_ece_and_curve(y_true, y_pred, confs)

    field_metrics = {
        ft: {
            "count": len(d["y_true"]),
            "accuracy": round(accuracy_score(d["y_true"], d["y_pred"]) * 100, 2),
        }
        for ft, d in per_field.items()
    }

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "hallucination_f1": f1,
        "false_rejection_rate": frr,
        "ece": ece,
        "calibration_curve": curve,
        "avg_latency_ms": avg_latency_ms,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "per_field": field_metrics,
        "_raw_signals": signal_matrix,
        "_y_true": y_true,
        "_y_pred": y_pred,
    }


def run_learned_calibration(X, y_true, y_pred):
    """5-fold CV Logistic Regression (Platt-style) calibrator on the 4 evidence signals."""
    X = np.array(X)
    y_correct = np.array([1 if yt == yp else 0 for yt, yp in zip(y_true, y_pred)])
    oof_probs = np.zeros(len(y_correct))

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for train_idx, val_idx in skf.split(X, y_correct):
        clf = LogisticRegression(C=1.0, max_iter=500)
        clf.fit(X[train_idx], y_correct[train_idx])
        oof_probs[val_idx] = clf.predict_proba(X[val_idx])[:, 1]

    ece, curve = compute_ece_and_curve(y_true, y_pred, oof_probs)
    # Fit final weights on full set for interpretability
    final_clf = LogisticRegression(C=1.0, max_iter=500).fit(X, y_correct)
    weights = {
        "ocr": round(float(final_clf.coef_[0][0]), 4),
        "layout": round(float(final_clf.coef_[0][1]), 4),
        "visual": round(float(final_clf.coef_[0][2]), 4),
        "numeric_structural": round(float(final_clf.coef_[0][3]), 4),
        "intercept": round(float(final_clf.intercept_[0]), 4),
    }
    return ece, curve, weights


def main():
    with open("data/processed/cord_verification_benchmark.json", "r", encoding="utf-8") as f:
        base_benchmark = json.load(f)
    with open("data/processed/cord_ocr_evidence.json", "r", encoding="utf-8") as f:
        ocr_db = json.load(f)

    expanded_benchmark = build_expanded_5field_cases(base_benchmark, ocr_db)
    print(f"\nExpanded 5-Field Benchmark: {len(base_benchmark)} -> {len(expanded_benchmark)} cases")

    baselines = {
        "Raw VLM (No Verifier)": (verify_raw_vlm, {}),
        "OCR-Only Verifier": (verify_ocr_only, {}),
        "Uniform Evidence Fusion": (verify_uniform_fusion, {}),
        "Field-Aware Verifier (Ours)": (verify_field_aware, {}),
    }

    baseline_results = {}
    print("\n" + "=" * 102)
    print(f"1. BASELINE COMPARISON ({len(expanded_benchmark)} CASES ACROSS ALL 5 FIELD TYPES)")
    print(f"{'Method':<28} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'FRR':>6} | {'ECE':>6} | {'Latency':>9}")
    print("-" * 102)
    for name, (fn, kw) in baselines.items():
        m = evaluate_fn(expanded_benchmark, ocr_db, fn, **kw)
        baseline_results[name] = m
        print(f"{name:<28} | {m['accuracy']:>5.1f}% | {m['precision']:>5.1f}% | {m['recall']:>5.1f}% | {m['hallucination_f1']:>5.1f}% | {m['false_rejection_rate']:>5.1f}% | {m['ece']:>6.4f} | {m['avg_latency_ms']:>6.3f} ms")

    # Learned Calibration on Field-Aware 4 Signals
    ours = baseline_results["Field-Aware Verifier (Ours)"]
    cal_ece, cal_curve, learned_weights = run_learned_calibration(
        ours["_raw_signals"], ours["_y_true"], ours["_y_pred"]
    )
    print("\n" + "=" * 75)
    print("2. LEARNED PLATT / LOGISTIC CALIBRATION (5-FOLD CV ON 4 SIGNALS)")
    print(f"   Heuristic ECE: {ours['ece']:.4f}  -->  Learned Calibrated ECE: {cal_ece:.4f}")
    print(f"   Learned Signal Weights: {learned_weights}")
    print("=" * 75)

    # Ablations
    ablations = {
        "Full Field-Aware (All 4 Signals)": dict(use_ocr=True, use_layout=True, use_visual=True, use_numeric=True),
        "w/o OCR Signal": dict(use_ocr=False, use_layout=True, use_visual=True, use_numeric=True),
        "w/o Layout/Spatial Signal": dict(use_ocr=True, use_layout=False, use_visual=True, use_numeric=True),
        "w/o Visual Signal": dict(use_ocr=True, use_layout=True, use_visual=False, use_numeric=True),
        "w/o Numerical/Structural Signal": dict(use_ocr=True, use_layout=True, use_visual=True, use_numeric=False),
    }
    ablation_results = {}
    for name, kw in ablations.items():
        m = evaluate_fn(expanded_benchmark, ocr_db, verify_field_aware, **kw)
        m.pop("_raw_signals", None)
        m.pop("_y_true", None)
        m.pop("_y_pred", None)
        ablation_results[name] = m

    print("\n3. PER-FIELD-TYPE ACCURACY (ALL 5 FIELD TYPES)")
    print("-" * 55)
    for ft, stats in ours["per_field"].items():
        print(f"  {ft:<20} | Samples: {stats['count']:>3} | Accuracy: {stats['accuracy']:>5.1f}%")
    print("-" * 55)

    # Clean internal arrays before saving JSON
    for m in baseline_results.values():
        m.pop("_raw_signals", None)
        m.pop("_y_true", None)
        m.pop("_y_pred", None)

    report = {
        "total_cases": len(expanded_benchmark),
        "labels": LABELS,
        "baselines": baseline_results,
        "ablations": ablation_results,
        "learned_calibration": {
            "heuristic_ece": ours["ece"],
            "calibrated_ece": cal_ece,
            "learned_weights": learned_weights,
            "calibration_curve": cal_curve,
        },
    }
    os.makedirs("results", exist_ok=True)
    with open("results/full_research_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSUCCESS: Saved 5-Field + Learned Calibration report to results/full_research_report.json\n")


if __name__ == "__main__":
    main()