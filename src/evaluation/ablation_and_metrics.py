import json
import os
import sys
import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, confusion_matrix

sys.path.append(os.path.abspath("."))
from src.verifier.verifiers import (
    verify_raw_vlm,
    verify_ocr_only,
    verify_uniform_fusion,
    verify_field_aware,
)

LABELS = ["SUPPORTED", "CONFLICT", "INSUFFICIENT_EVIDENCE"]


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


def evaluate_fn(benchmark, ocr_db, fn, **kwargs):
    y_true, y_pred, confs = [], [], []
    per_field = {}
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

    # False Rejection Rate: % of truly SUPPORTED answers wrongly flagged as CONFLICT / INSUFFICIENT
    supported_indices = [i for i, y in enumerate(y_true) if y == "SUPPORTED"]
    false_rejects = sum(1 for i in supported_indices if y_pred[i] != "SUPPORTED")
    frr = round((false_rejects / len(supported_indices)) * 100, 2) if supported_indices else 0.0

    field_metrics = {}
    for ft, d in per_field.items():
        field_metrics[ft] = {
            "count": len(d["y_true"]),
            "accuracy": round(accuracy_score(d["y_true"], d["y_pred"]) * 100, 2)
        }

    return {
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "hallucination_f1": f1,
        "false_rejection_rate": frr,
        "ece": compute_ece(y_true, y_pred, confs),
        "avg_latency_ms": avg_latency_ms,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=LABELS).tolist(),
        "per_field": field_metrics
    }


def run_full_suite():
    with open("data/processed/cord_verification_benchmark.json", "r", encoding="utf-8") as f:
        benchmark = json.load(f)
    with open("data/processed/cord_ocr_evidence.json", "r", encoding="utf-8") as f:
        ocr_db = json.load(f)

    # 1. Baseline Comparison
    baselines = {
        "Raw VLM (No Verifier)": (verify_raw_vlm, {}),
        "OCR-Only Verifier": (verify_ocr_only, {}),
        "Uniform Evidence Fusion": (verify_uniform_fusion, {}),
        "Field-Aware Verifier (Ours)": (verify_field_aware, {}),
    }

    baseline_results = {}
    print("\n" + "=" * 102)
    print("1. BASELINE COMPARISON")
    print(f"{'Method':<28} | {'Acc':>6} | {'Prec':>6} | {'Rec':>6} | {'F1':>6} | {'FRR':>6} | {'ECE':>6} | {'Latency':>9}")
    print("-" * 102)
    for name, (fn, kw) in baselines.items():
        m = evaluate_fn(benchmark, ocr_db, fn, **kw)
        baseline_results[name] = m
        print(f"{name:<28} | {m['accuracy']:>5.1f}% | {m['precision']:>5.1f}% | {m['recall']:>5.1f}% | {m['hallucination_f1']:>5.1f}% | {m['false_rejection_rate']:>5.1f}% | {m['ece']:>6.4f} | {m['avg_latency_ms']:>6.3f} ms")

    # 2. Ablation Study
    ablations = {
        "Full Field-Aware (All 4 Signals)": dict(use_ocr=True, use_layout=True, use_visual=True, use_numeric=True),
        "w/o OCR Signal": dict(use_ocr=False, use_layout=True, use_visual=True, use_numeric=True),
        "w/o Layout/Spatial Signal": dict(use_ocr=True, use_layout=False, use_visual=True, use_numeric=True),
        "w/o Visual Signal": dict(use_ocr=True, use_layout=True, use_visual=False, use_numeric=True),
        "w/o Numerical/Structural Signal": dict(use_ocr=True, use_layout=True, use_visual=True, use_numeric=False),
    }

    ablation_results = {}
    print("\n" + "=" * 88)
    print("2. ABLATION STUDY (IMPACT OF REMOVING EACH EVIDENCE SIGNAL)")
    print(f"{'Configuration':<35} | {'Acc':>6} | {'Halluc F1':>9} | {'FRR':>6} | {'ECE':>6}")
    print("-" * 88)
    for name, kw in ablations.items():
        m = evaluate_fn(benchmark, ocr_db, verify_field_aware, **kw)
        ablation_results[name] = m
        print(f"{name:<35} | {m['accuracy']:>5.1f}% | {m['hallucination_f1']:>8.1f}% | {m['false_rejection_rate']:>5.1f}% | {m['ece']:>6.4f}")

    # 3. Per-Field Breakdown
    print("\n" + "=" * 55)
    print("3. PER-FIELD-TYPE ACCURACY (FIELD-AWARE VERIFIER)")
    print("-" * 55)
    for ft, stats in baseline_results["Field-Aware Verifier (Ours)"]["per_field"].items():
        print(f"  {ft:<20} | Samples: {stats['count']:>3} | Accuracy: {stats['accuracy']:>5.1f}%")
    print("=" * 55)

    report = {
        "labels": LABELS,
        "baselines": baseline_results,
        "ablations": ablation_results
    }
    os.makedirs("results", exist_ok=True)
    with open("results/full_research_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print("\nSUCCESS: Saved complete research report to results/full_research_report.json\n")


if __name__ == "__main__":
    run_full_suite()