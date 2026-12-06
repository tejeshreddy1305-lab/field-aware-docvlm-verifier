import json
import os
import sys
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.append(os.path.abspath("."))
from src.verifier.verifiers import (
    detect_field_type,
    verify_raw_vlm,
    verify_ocr_only,
    verify_uniform_fusion,
    verify_field_aware,
)

st.set_page_config(page_title="Field-Aware DocVLM Verifier", layout="wide")


@st.cache_data
def load_data():
    with open("data/processed/cord_verification_benchmark.json", "r", encoding="utf-8") as f:
        benchmark = json.load(f)
    with open("data/processed/cord_ocr_evidence.json", "r", encoding="utf-8") as f:
        ocr_db = json.load(f)
    with open("results/pilot_benchmark_results.json", "r", encoding="utf-8") as f:
        results = json.load(f)
    return benchmark, ocr_db, results


def draw_evidence_box(image_path, bbox, verdict):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if bbox:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        color = (34, 197, 94) if verdict == "SUPPORTED" else (239, 68, 68)  # Green or Red
        cv2.rectangle(img_rgb, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), color, 4)
        cv2.putText(
            img_rgb,
            verdict,
            (x1, max(25, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            color,
            2,
        )
    return Image.fromarray(img_rgb)


benchmark, ocr_db, eval_results = load_data()

st.title("Field-Aware Evidence Verification for Document VLMs")
st.caption("Team 13 · CSE-A · VEMU Institute of Technology | Post-Hoc Hallucination Detection Pipeline")

tab1, tab2 = st.tabs(["Live Verification Explorer", "Benchmark Evaluation (144 Cases)"])

with tab1:
    # Filter controls
    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        filter_verdict = st.selectbox(
            "Filter by Expected Verdict",
            ["ALL", "SUPPORTED", "CONFLICT", "INSUFFICIENT_EVIDENCE"],
        )

    filtered = [
        c for c in benchmark
        if filter_verdict == "ALL" or c["expected_verdict"] == filter_verdict
    ]

    with col_f2:
        case_labels = [
            f"{c['case_id']} | Claim: {c['claim']} | Source: {c['source']}"
            for c in filtered
        ]
        selected_idx = st.selectbox("Select Test Case", range(len(filtered)), format_func=lambda i: case_labels[i])

    case = filtered[selected_idx]
    sid = case["sample_id"]
    img_path = os.path.join("data", "raw", "cord", f"{sid}.png")
    ocr_data = ocr_db.get(sid, {})

    # Allow live interactive editing of the VLM claim to test the verifier on the spot
    st.markdown("---")
    c_q, c_claim = st.columns(2)
    with c_q:
        live_question = st.text_input("Question", value=case["question"])
    with c_claim:
        live_claim = st.text_input("VLM Generated Answer (Edit to test live!)", value=str(case["claim"]))

    live_case = {**case, "question": live_question, "claim": live_claim}
    field_type = detect_field_type(live_question, live_claim)

    # Run all 4 verifiers
    out_raw = verify_raw_vlm(live_case, ocr_data)
    out_ocr = verify_ocr_only(live_case, ocr_data)
    out_uni = verify_uniform_fusion(live_case, ocr_data)
    out_ours = verify_field_aware(live_case, ocr_data)

    left, right = st.columns([1, 1.2])

    with left:
        st.subheader("Document & Evidence Region")
        annotated_img = draw_evidence_box(img_path, out_ours["evidence_bbox"], out_ours["verdict"])
        if annotated_img:
            st.image(annotated_img, use_container_width=True)
        st.caption(f"Receipt ID: {sid} | Ground Truth: {case['ground_truth']} | OCR Tokens: {len(ocr_data.get('tokens', []))}")

    with right:
        st.subheader("Field-Aware Verifier Verdict")
        verdict = out_ours["verdict"]
        if verdict == "SUPPORTED":
            st.success(f"**VERDICT: {verdict}**  (Confidence: {out_ours['confidence']:.2%})")
        elif verdict == "CONFLICT":
            st.error(f"**VERDICT: {verdict}**  (Confidence: {out_ours['confidence']:.2%})")
        else:
            st.warning(f"**VERDICT: {verdict}**  (Confidence: {out_ours['confidence']:.2%})")

        m1, m2, m3 = st.columns(3)
        m1.metric("Detected Field Type", field_type)
        m2.metric("Failure Reason", out_ours["failure_reason"])
        m3.metric("Expected Label", case["expected_verdict"])

        st.markdown("### Baseline Comparison on This Case")
        comp_df = pd.DataFrame([
            {"Method": "Raw VLM", "Verdict": out_raw["verdict"], "Confidence": out_raw["confidence"], "Reason": out_raw["failure_reason"]},
            {"Method": "OCR-Only", "Verdict": out_ocr["verdict"], "Confidence": out_ocr["confidence"], "Reason": out_ocr["failure_reason"]},
            {"Method": "Uniform Fusion", "Verdict": out_uni["verdict"], "Confidence": out_uni["confidence"], "Reason": out_uni["failure_reason"]},
            {"Method": "Field-Aware (Ours)", "Verdict": out_ours["verdict"], "Confidence": out_ours["confidence"], "Reason": out_ours["failure_reason"]},
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

with tab2:
    st.subheader("Pilot Benchmark Results (CORD-v2 · 144 Verification Cases)")
    rows = []
    for method, metrics in eval_results.items():
        rows.append({
            "Method": method,
            "Accuracy (%)": metrics["accuracy"],
            "Hallucination F1 (%)": metrics["hallucination_f1"],
            "Calibration ECE (↓ better)": metrics["ece"],
            "Avg Latency (ms)": metrics["avg_latency_ms"],
        })
    res_df = pd.DataFrame(rows)
    st.dataframe(res_df, use_container_width=True, hide_index=True)
    st.bar_chart(res_df.set_index("Method")[["Accuracy (%)", "Hallucination F1 (%)"]])