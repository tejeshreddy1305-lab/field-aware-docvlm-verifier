import json
import os
import pickle
import sys
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import RandomForestClassifier

sys.path.append(os.path.abspath("."))
from src.verifier.feature_extractor import FEATURE_NAMES, extract_evidence_features

LABELS = ["SUPPORTED", "CONFLICT", "INSUFFICIENT_EVIDENCE"]
LABEL_TO_ID = {lbl: i for i, lbl in enumerate(LABELS)}


def main():
    os.makedirs("results/paper_figures", exist_ok=True)

    with open("results/multidomain_research_report.json", "r", encoding="utf-8") as f:
        report = json.load(f)
    with open("data/processed/multidomain_600_benchmark.json", "r", encoding="utf-8") as f:
        all_cases = json.load(f)

    all_ocr = {}
    for fname in ["cord_ocr_evidence.json", "sroie_ocr_evidence.json", "funsd_ocr_evidence.json"]:
        p = os.path.join("data", "processed", fname)
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                all_ocr.update(json.load(f))

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "figure.dpi": 300,
    })

    # =========================================================================
    # FIGURE 1: Multi-Domain Baseline Comparison (600 Cases)
    # =========================================================================
    baselines = report["baselines"]
    methods = [
        "Raw VLM\n(No Verifier)",
        "Heuristic\nField-Aware",
        "Uniform\nFusion",
        "OCR-Only\nVerifier",
        "Trained ML\nMeta-Verifier",
    ]
    keys = [
        "Raw VLM (No Verifier)",
        "Heuristic Field-Aware",
        "Uniform Evidence Fusion",
        "OCR-Only Verifier",
        "Trained ML Meta-Verifier (Ours)",
    ]
    accs = [baselines[k]["accuracy"] for k in keys]
    f1s = [baselines[k]["hallucination_f1"] for k in keys]

    x = np.arange(len(methods))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.5, 4.3))
    b1 = ax.bar(x - w / 2, accs, w, label="3-Way Accuracy (%)", color="#2563eb")
    b2 = ax.bar(x + w / 2, f1s, w, label="Hallucination Detection F1 (%)", color="#10b981")

    ax.set_ylabel("Score (%)")
    ax.set_title("Multi-Domain Verification Benchmark (600 Cases: CORD + SROIE + FUNSD)")
    ax.set_xticks(x)
    ax.set_xticklabels(methods)
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend(loc="upper left")

    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                    xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

    plt.tight_layout()
    plt.savefig("results/paper_figures/fig1_multidomain_comparison.png", dpi=300)
    plt.close()

    # =========================================================================
    # FIGURE 2: Zero-Shot Cross-Domain Transfer & Top Feature Importances
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.2))

    zs = report["cross_domain_transfer"]
    dom_labels = ["CORD Receipts\n(In-Domain CV)", "SROIE Invoices\n(Zero-Shot)", "FUNSD Forms\n(Zero-Shot)"]
    dom_accs = [zs["CORD_RECEIPT"]["accuracy"], zs["SROIE_INVOICE"]["accuracy"], zs["FUNSD_FORM"]["accuracy"]]
    bars = ax1.bar(dom_labels, dom_accs, color=["#3b82f6", "#059669", "#0d9488"], width=0.52)
    ax1.set_ylim(0, 110)
    ax1.set_ylabel("Accuracy (%)")
    ax1.set_title("Zero-Shot Cross-Domain Generalization")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    for bar in bars:
        h = bar.get_height()
        ax1.annotate(f"{h:.1f}%", xy=(bar.get_x() + bar.get_width() / 2, h),
                     xytext=(0, 3), textcoords="offset points", ha="center", fontsize=9, fontweight="bold")

    top_feats = list(report["feature_importances"].items())[:8][::-1]
    f_names = [k for k, _ in top_feats]
    f_vals = [v for _, v in top_feats]
    ax2.barh(f_names, f_vals, color="#6366f1")
    ax2.set_xlabel("Gini Feature Importance")
    ax2.set_title("Top 8 Learned Evidence Features")
    ax2.grid(axis="x", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig("results/paper_figures/fig2_zeroshot_and_features.png", dpi=300)
    plt.close()

    # =========================================================================
    # FIGURE 3: Selective Abstention Risk-Coverage Curve (Out-of-Fold)
    # =========================================================================
    X, y = [], []
    for c in all_cases:
        vec, _ = extract_evidence_features(c, all_ocr[c["sample_id"]], image_path=c["image_path"])
        X.append(vec)
        y.append(LABEL_TO_ID[c["expected_verdict"]])
    X, y = np.array(X), np.array(y)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_preds = np.zeros(len(y), dtype=int)
    oof_confs = np.zeros(len(y), dtype=float)
    for tr, va in skf.split(X, y):
        clf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42, class_weight="balanced")
        clf.fit(X[tr], y[tr])
        probs = clf.predict_proba(X[va])
        oof_preds[va] = np.argmax(probs, axis=1)
        oof_confs[va] = np.max(probs, axis=1)

    order = np.argsort(-oof_confs)
    sorted_correct = (oof_preds[order] == y[order]).astype(float)
    coverages = np.linspace(0.20, 1.00, 40)
    sel_accs = []
    for cov in coverages:
        k = max(1, int(cov * len(sorted_correct)))
        sel_accs.append(float(np.mean(sorted_correct[:k])) * 100.0)

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.plot(coverages * 100, sel_accs, marker="o", markersize=3.5, linewidth=2, color="#2563eb", label="Trained ML Meta-Verifier")
    ax.axhline(96.83, linestyle="--", color="#64748b", label="Full-Coverage Accuracy (96.83%)")
    ax.set_xlabel("Automated Coverage (% of Documents Auto-Verified Without Human Review)")
    ax.set_ylabel("Selective Verification Accuracy (%)")
    ax.set_title("Risk-Coverage Tradeoff via Calibrated Trust Thresholding")
    ax.set_ylim(92, 100.5)
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower left")

    plt.tight_layout()
    plt.savefig("results/paper_figures/fig3_risk_coverage_curve.png", dpi=300)
    plt.close()

    # =========================================================================
    # LATEX TABLES FOR IEEE / ACM PAPER
    # =========================================================================
    latex_lines = [
        "% Auto-generated IEEE/ACM LaTeX Tables for DocVLM TrustShield",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Multi-Domain Verification Performance across 600 Cases (CORD, SROIE, FUNSD).}",
        "\\begin{tabular}{lcccc}",
        "\\hline",
        "\\textbf{Method} & \\textbf{Accuracy (\\%)} & \\textbf{Halluc. F1 (\\%)} & \\textbf{ECE ($\\downarrow$)} & \\textbf{Latency (ms)} \\\\",
        "\\hline",
    ]
    for k in keys:
        m = baselines[k]
        bold = "\\textbf{" if "Trained ML" in k else ""
        endb = "}" if "Trained ML" in k else ""
        latex_lines.append(
            f"{bold}{k}{endb} & {bold}{m['accuracy']:.2f}{endb} & {bold}{m['hallucination_f1']:.2f}{endb} & "
            f"{bold}{m['ece']:.4f}{endb} & {m['avg_latency_ms']:.2f} \\\\"
        )
    latex_lines.extend([
        "\\hline",
        "\\end{tabular}",
        "\\label{tab:multidomain}",
        "\\end{table}",
        "",
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Zero-Shot Cross-Domain Transfer (Trained Exclusively on CORD Receipts).}",
        "\\begin{tabular}{llcc}",
        "\\hline",
        "\\textbf{Target Domain} & \\textbf{Evaluation Protocol} & \\textbf{Samples} & \\textbf{Accuracy (\\%)} \\\\",
        "\\hline",
        f"CORD Receipts & 5-Fold In-Domain CV & 200 & {zs['CORD_RECEIPT']['accuracy']:.2f} \\\\",
        f"SROIE Invoices & Zero-Shot Transfer & 200 & \\textbf{{{zs['SROIE_INVOICE']['accuracy']:.2f}}} \\\\",
        f"FUNSD Forms & Zero-Shot Transfer & 200 & \\textbf{{{zs['FUNSD_FORM']['accuracy']:.2f}}} \\\\",
        "\\hline",
        "\\end{tabular}",
        "\\label{tab:zeroshot}",
        "\\end{table}",
    ])

    with open("results/paper_tables.tex", "w", encoding="utf-8") as f:
        f.write("\n".join(latex_lines))

    print("\nSUCCESS: Generated 3 publication figures in results/paper_figures/ and LaTeX tables in results/paper_tables.tex!\n")


if __name__ == "__main__":
    main()