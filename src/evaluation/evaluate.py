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


def run_evaluation():
    with open("data/processed/cord_verification_benchmark.json", "r", encoding="utf-8") as f:
        benchmark = json.load(f)
    with open("data/processed/cord_ocr_evidence.json", "r", encoding="utf-8") as f:
        ocr_db = json.load(f)

    methods = {
        "Raw VLM (No Verifier)": verify_raw_vlm,
        "OCR-Only Verifier": verify_ocr_only,
        "Uniform Evidence Fusion": verify_uniform_fusion,
        "Field-Aware Verifier (Ours)": verify_field_aware,
    }

    labels = ["SUPPORTED", "CONFLICT", "INSUFFICIENT_EVIDENCE"]
    print("\n" + "=" * 88)
    print(f"{'Method':<30} | {'Acc':>6} | {'Halluc F1':>9} | {'ECE':>6} | {'Latency(ms)':>11}")
    print("-" * 88)

    all_results = {}

    for name, fn in methods.items():
        y_true, y_pred, confs = [], [], []
        start = time.time()

        for case in benchmark:
            ocr_data = ocr_db.get(case["sample_id"], {})
            out = fn(case, ocr_data)
            y_true.append(case["expected_verdict"])
            y_pred.append(out["verdict"])
            confs.append(out["confidence"])

        avg_latency_ms = round(((time.time() - start) * 1000) / len(benchmark), 3)
        acc = round(accuracy_score(y_true, y_pred) * 100, 2)

        # Hallucination detection F1 (treating CONFLICT + INSUFFICIENT_EVIDENCE as "Unsupported/Hallucinated")
        bin_true = [0 if y == "SUPPORTED" else 1 for y in y_true]
        bin_pred = [0 if y == "SUPPORTED" else 1 for y in y_pred]
        halluc_f1 = round(f1_score(bin_true, bin_pred, zero_division=0) * 100, 2)
        ece = compute_ece(y_true, y_pred, confs)

        print(f"{name:<30} | {acc:>5.2f}% | {halluc_f1:>8.2f}% | {ece:>6.4f} | {avg_latency_ms:>9.3f} ms")
        all_results[name] = {
            "accuracy": acc,
            "hallucination_f1": halluc_f1,
            "ece": ece,
            "avg_latency_ms": avg_latency_ms,
            "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist()
        }

    print("=" * 88)

    os.makedirs("results", exist_ok=True)
    with open("results/pilot_benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print("Saved detailed results & 3-way confusion matrices to results/pilot_benchmark_results.json\n")


if __name__ == "__main__":
    run_evaluation()