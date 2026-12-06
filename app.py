import io
import json
import os
import re
import sys
import tempfile
import cv2
import fitz  # PyMuPDF
from fpdf import FPDF
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

sys.path.append(os.path.abspath("."))
from src.evidence.ocr_layout import OCRLayoutExtractor
from src.vlm.live_vlm import LiveGeminiVLM
from src.verifier.verifiers import (
    detect_field_type,
    verify_raw_vlm,
    verify_ocr_only,
    verify_uniform_fusion,
    verify_field_aware,
)

st.set_page_config(
    page_title="DocVLM TrustShield | Field-Aware Verification",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_ocr_engine():
    return OCRLayoutExtractor()


@st.cache_data
def load_benchmark_data():
    with open("data/processed/cord_verification_benchmark.json", "r", encoding="utf-8") as f:
        benchmark = json.load(f)
    with open("data/processed/cord_ocr_evidence.json", "r", encoding="utf-8") as f:
        ocr_db = json.load(f)
    with open("results/full_research_report.json", "r", encoding="utf-8") as f:
        report = json.load(f)
    return benchmark, ocr_db, report


def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


def load_document_pages(uploaded_file, apply_blur=False, max_pages=8):
    page_paths = []
    if uploaded_file.name.lower().endswith(".pdf"):
        pdf_bytes = uploaded_file.getvalue()
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
        num_pages = min(len(doc), max_pages)
        for i in range(num_pages):
            with tempfile.NamedTemporaryFile(delete=False, suffix=f"_p{i+1}.png") as tmp:
                temp_path = tmp.name
            pix = doc[i].get_pixmap(dpi=200)
            pix.save(temp_path)
            if apply_blur:
                cv_img = cv2.imread(temp_path)
                cv_img = cv2.GaussianBlur(cv_img, (9, 9), 0)
                cv2.imwrite(temp_path, cv_img)
            page_paths.append(temp_path)
        doc.close()
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            temp_path = tmp.name
        img = Image.open(uploaded_file).convert("RGB")
        img.save(temp_path)
        if apply_blur:
            cv_img = cv2.imread(temp_path)
            cv_img = cv2.GaussianBlur(cv_img, (9, 9), 0)
            cv2.imwrite(temp_path, cv_img)
        page_paths.append(temp_path)
    return page_paths


def find_best_page_for_question(question, pages_ocr):
    if len(pages_ocr) == 1:
        return 0
    q_words = [
        w for w in re.findall(r"[a-zA-Z0-9]{3,}", question.lower())
        if w not in {"what", "the", "this", "from", "with", "does", "show", "give", "find"}
    ]
    if not q_words:
        return 0
    best_idx, best_hits = 0, -1
    for idx, ocr_data in enumerate(pages_ocr):
        page_text = " ".join(t["text"].lower() for t in ocr_data.get("tokens", []))
        hits = sum(1 for w in q_words if w in page_text)
        if hits > best_hits:
            best_hits = hits
            best_idx = idx
    return best_idx


def crop_evidence_region(image_path, bbox, pad=28):
    if not image_path or not bbox or not os.path.exists(image_path):
        return None
    img = cv2.imread(image_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
    cx2, cy2 = min(w, x2 + pad), min(h, y2 + pad)
    if cx2 <= cx1 or cy2 <= cy1:
        return None
    crop = img[cy1:cy2, cx1:cx2]
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


def draw_boxes(image_path, boxes_with_verdicts, all_tokens=None, show_all_ocr=False):
    img = cv2.imread(image_path)
    if img is None:
        return None
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if show_all_ocr and all_tokens:
        for t in all_tokens:
            tx1, ty1, tx2, ty2 = [int(v) for v in t["bbox"]]
            cv2.rectangle(img_rgb, (tx1, ty1), (tx2, ty2), (100, 149, 237), 1)

    for bbox, label, verdict in boxes_with_verdicts:
        if not bbox:
            continue
        x1, y1, x2, y2 = [int(v) for v in bbox]
        if verdict == "SUPPORTED":
            color = (34, 197, 94)
        elif verdict == "CONFLICT":
            color = (239, 68, 68)
        else:
            color = (245, 158, 11)
        cv2.rectangle(img_rgb, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), color, 4)
        cv2.putText(
            img_rgb,
            label,
            (x1, max(24, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            color,
            2,
        )
    return Image.fromarray(img_rgb)


def render_signal_bars(signals):
    st.markdown("#### 4-Signal Evidence Breakdown")
    labels = {
        "ocr": "OCR / Text Match",
        "layout": "Layout / Spatial Alignment",
        "visual": "Visual Clarity (OpenCV)",
        "numeric_structural": "Numerical / Structural Check",
    }
    for key, label in labels.items():
        val = float(signals.get(key, 0.0))
        c1, c2 = st.columns([3.5, 1])
        with c1:
            st.progress(min(1.0, max(0.0, val)), text=label)
        with c2:
            st.markdown(f"**{val:.2f}**")


def render_verdict_banner(out):
    v = out["verdict"]
    conf = out["confidence"]
    if v == "SUPPORTED":
        st.success(f"**VERDICT: {v}** · Trust Score: **{conf:.1%}**")
    elif v == "CONFLICT":
        st.error(f"**VERDICT: {v}** · Confidence: **{conf:.1%}** (`{out['failure_reason']}`)")
    else:
        st.warning(f"**VERDICT: {v}** · Confidence: **{conf:.1%}** (`{out['failure_reason']}`)")


def sanitize_pdf_text(text):
    return str(text).encode("latin-1", errors="replace").decode("latin-1")


def build_pdf_certificate(doc_name, doc_type, trust_score, rows, annotated_img_path=None):
    """Generates a downloadable PDF Trust Certificate for a verified document."""
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 16)
    pdf.cell(0, 10, sanitize_pdf_text("DocVLM TrustShield - Verification Certificate"), ln=True)

    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 6, sanitize_pdf_text(f"Document: {doc_name} | Type: {doc_type}"), ln=True)
    pdf.cell(0, 6, sanitize_pdf_text(f"Overall Document Trust Score: {trust_score}%"), ln=True)
    pdf.ln(4)

    if annotated_img_path and os.path.exists(annotated_img_path):
        try:
            pdf.image(annotated_img_path, w=95)
            pdf.ln(4)
        except Exception:
            pass

    pdf.set_font("Helvetica", "B", 10)
    pdf.cell(55, 7, "Field Type", border=1)
    pdf.cell(45, 7, "VLM Claim", border=1)
    pdf.cell(38, 7, "Verdict", border=1)
    pdf.cell(52, 7, "Reason", border=1, ln=True)

    pdf.set_font("Helvetica", "", 9)
    for r in rows:
        pdf.cell(55, 7, sanitize_pdf_text(str(r.get("Field Type", ""))[:26]), border=1)
        pdf.cell(45, 7, sanitize_pdf_text(str(r.get("VLM Claim", ""))[:22]), border=1)
        pdf.cell(38, 7, sanitize_pdf_text(str(r.get("Verdict", ""))[:18]), border=1)
        pdf.cell(52, 7, sanitize_pdf_text(str(r.get("Reason", ""))[:25]), border=1, ln=True)

    out_bytes = pdf.output(dest="S")
    return bytes(out_bytes) if isinstance(out_bytes, (bytes, bytearray)) else out_bytes.encode("latin-1")


# =============================================================================
# SIDEBAR: LIVE MODEL SETTINGS & STRESS TESTER
# =============================================================================
with st.sidebar:
    st.header("⚙️ Live VLM Configuration")
    api_key = get_api_key()
    if api_key:
        st.success("🟢 Live VLM Connected")
    else:
        api_key = st.text_input("Google AI Studio API Key", type="password")

    model_id = st.selectbox(
        "Base VLM Model",
        ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"],
        index=0,
    )

    st.markdown("---")
    st.subheader("🧪 Hallucination Stress-Tester")
    stress_blur = st.toggle(
        "Degrade Document (Blur/Noise)",
        value=False,
        help="Simulates poor scans to test if our middleware catches VLM misreads.",
    )
    auto_correct_on = st.toggle(
        "Closed-Loop Self-Correction",
        value=True,
        help="Re-prompts VLM with OCR evidence on CONFLICT, then re-verifies the corrected answer.",
    )
    auto_route_pdf = st.toggle(
        "Auto-Route Multi-Page PDFs",
        value=True,
        help="Automatically finds the PDF page containing the answer.",
    )
    show_ocr_overlay = st.toggle("Overlay All OCR Boxes", value=False)

    st.markdown("---")
    if "session_stats" not in st.session_state:
        st.session_state.session_stats = {
            "queries": 0,
            "supported": 0,
            "conflicts": 0,
            "closed_loop_fixes": 0,
        }
    st.subheader("📈 Live Session Metrics")
    s = st.session_state.session_stats
    c_s1, c_s2 = st.columns(2)
    c_s1.metric("Queries", s["queries"])
    c_s2.metric("Conflicts Caught", s["conflicts"])
    c_s3, c_s4 = st.columns(2)
    c_s3.metric("Supported", s["supported"])
    c_s4.metric("Verified Fixes", s["closed_loop_fixes"])

# =============================================================================
# MAIN HEADER & TABS
# =============================================================================
st.title("🛡️ DocVLM TrustShield — Field-Aware Verification Middleware")
st.caption(
    "Team 13 · Dept. of CSE, VEMU Institute of Technology | Closed-Loop Multi-Page & Batch Document Verification"
)

tab_arena, tab_xray, tab_batch, tab_bench, tab_eval = st.tabs([
    "⚔️ Live Comparison Arena",
    "🩻 One-Click Document X-Ray",
    "📦 Batch Document Auditor",
    "🔍 Benchmark Explorer",
    "📊 Research & Calibration",
])

# =============================================================================
# TAB 1: LIVE COMPARISON ARENA (MULTI-PAGE + CLOSED-LOOP + ZOOM CROP)
# =============================================================================
with tab_arena:
    st.markdown(
        "Upload **any single image or multi-page PDF** and chat with it. Compare the **Raw Existing VLM (Left)** "
        "against **Our Closed-Loop Verified System (Right)** with zoomed visual proof."
    )

    uploaded_arena = st.file_uploader(
        "Upload Document (PNG / JPG / Multi-Page PDF)",
        type=["png", "jpg", "jpeg", "pdf"],
        key="arena_uploader",
    )

    if uploaded_arena is not None:
        file_sig = f"{uploaded_arena.name}_{uploaded_arena.size}_{stress_blur}"
        if st.session_state.get("arena_file_sig") != file_sig:
            page_paths = load_document_pages(uploaded_arena, apply_blur=stress_blur)
            pages_ocr = []
            with st.spinner(f"Indexing {len(page_paths)} page(s) with RapidOCR + Layout..."):
                extractor = load_ocr_engine()
                for p in page_paths:
                    pages_ocr.append(extractor.extract(p))
            st.session_state["arena_file_sig"] = file_sig
            st.session_state["arena_pages"] = page_paths
            st.session_state["arena_pages_ocr"] = pages_ocr
            st.session_state["arena_active_page"] = 0
            st.session_state["arena_history"] = []

        page_paths = st.session_state["arena_pages"]
        pages_ocr = st.session_state["arena_pages_ocr"]
        num_pages = len(page_paths)

        col_doc, col_chat = st.columns([1, 1.5])
        with col_doc:
            st.subheader(f"Document Viewer ({num_pages} Page{'s' if num_pages > 1 else ''})")
            if num_pages > 1:
                selected_p = st.selectbox(
                    "Active Page",
                    range(num_pages),
                    index=st.session_state.get("arena_active_page", 0),
                    format_func=lambda i: f"Page {i + 1} of {num_pages}",
                )
                st.session_state["arena_active_page"] = selected_p
            else:
                st.session_state["arena_active_page"] = 0

            active_idx = st.session_state["arena_active_page"]
            active_img_path = page_paths[active_idx]
            active_ocr = pages_ocr[active_idx]

            latest_boxes = []
            if st.session_state["arena_history"]:
                last = st.session_state["arena_history"][-1]
                if last["page_idx"] == active_idx:
                    final_v = (
                        last["reverified"]
                        if (last["reverified"] and last["reverified"]["verdict"] == "SUPPORTED")
                        else last["verified"]
                    )
                    if final_v["evidence_bbox"]:
                        latest_boxes.append((final_v["evidence_bbox"], final_v["verdict"], final_v["verdict"]))

            ann_img = draw_boxes(active_img_path, latest_boxes, active_ocr["tokens"], show_ocr_overlay)
            st.image(ann_img, use_container_width=True)
            st.caption(
                f"Page {active_idx + 1}/{num_pages} | OCR Tokens: {len(active_ocr['tokens'])} | "
                f"OCR Time: {active_ocr['ocr_latency_ms']} ms"
            )

        with col_chat:
            st.subheader("Ask Anything About This Document")
            q_cols = st.columns(3)
            quick_q = None
            if q_cols[0].button("💰 What is the total amount?"):
                quick_q = "What is the total amount?"
            if q_cols[1].button("📅 What is the date?"):
                quick_q = "What is the date?"
            if q_cols[2].button("🚫 Trap: Customer GST No?"):
                quick_q = "What is the customer GST number?"

            user_prompt = st.chat_input("Ask a question about the document...") or quick_q

            if user_prompt:
                if not api_key:
                    st.error("Please add your Google AI Studio API Key in `.streamlit/secrets.toml` or the left sidebar.")
                else:
                    target_idx = (
                        find_best_page_for_question(user_prompt, pages_ocr)
                        if (num_pages > 1 and auto_route_pdf)
                        else st.session_state["arena_active_page"]
                    )
                    st.session_state["arena_active_page"] = target_idx
                    target_img = page_paths[target_idx]
                    target_ocr = pages_ocr[target_idx]

                    vlm = LiveGeminiVLM(api_key=api_key, model_id=model_id)
                    with st.spinner(f"Querying {model_id} on Page {target_idx + 1} & running Verification Middleware..."):
                        raw_out = vlm.ask_raw(target_img, user_prompt)
                        case_obj = {"question": user_prompt, "claim": raw_out["answer"]}
                        ver_out = verify_field_aware(case_obj, target_ocr, image_path=target_img)

                        correction = None
                        reverified = None
                        if auto_correct_on and ver_out["verdict"] == "CONFLICT":
                            correction = vlm.self_correct(
                                target_img,
                                user_prompt,
                                raw_out["answer"],
                                ver_out["failure_reason"],
                                target_ocr["tokens"],
                            )
                            corr_ans = correction["corrected_answer"]
                            if corr_ans.upper() != "NOT FOUND":
                                reverified = verify_field_aware(
                                    {"question": user_prompt, "claim": corr_ans},
                                    target_ocr,
                                    image_path=target_img,
                                )
                                if reverified["verdict"] == "SUPPORTED":
                                    st.session_state.session_stats["closed_loop_fixes"] += 1

                        st.session_state.session_stats["queries"] += 1
                        if ver_out["verdict"] == "SUPPORTED":
                            st.session_state.session_stats["supported"] += 1
                        else:
                            st.session_state.session_stats["conflicts"] += 1

                        st.session_state["arena_history"].append({
                            "question": user_prompt,
                            "page_idx": target_idx,
                            "img_path": target_img,
                            "raw": raw_out,
                            "verified": ver_out,
                            "correction": correction,
                            "reverified": reverified,
                        })
                        st.rerun()

            for turn in reversed(st.session_state["arena_history"]):
                with st.chat_message("user"):
                    page_tag = f" *(Routed to Page {turn['page_idx'] + 1})*" if num_pages > 1 else ""
                    st.markdown(f"**{turn['question']}**{page_tag}")

                c_left, c_right = st.columns(2)
                with c_left:
                    st.markdown(f"#### 🤖 Raw {turn['raw']['model']} (No Verifier)")
                    st.info(f"**Answer:** `{turn['raw']['answer']}`")
                    st.caption(f"Latency: {turn['raw']['latency_ms']} ms | ⚠️ No verification, no trust score, no proof box.")

                with c_right:
                    v_out = turn["verified"]
                    rev_out = turn["reverified"]
                    st.markdown("#### 🛡️ Our System (Closed-Loop Verified)")
                    render_verdict_banner(v_out)
                    st.markdown(
                        f"**Field Type:** `{v_out['field_type']}` · **Matched OCR:** `{v_out['evidence_text'] or 'None'}`"
                    )

                    if turn["correction"]:
                        corr_text = turn["correction"]["corrected_answer"]
                        if corr_text.upper() == "NOT FOUND":
                            st.warning("🔄 **Closed-Loop Result:** Confirmed field is **NOT FOUND** on document (prevented hallucination).")
                        elif rev_out and rev_out["verdict"] == "SUPPORTED":
                            st.success(
                                f"🔄 **Closed-Loop Verified Fix (`CONFLICT → SUPPORTED`):** `{corr_text}` "
                                f"· New Trust Score: **{rev_out['confidence']:.1%}**"
                            )
                        else:
                            st.error(
                                f"🔄 **Self-Correction Attempted:** `{corr_text}` — Still flagged as "
                                f"`{rev_out['verdict'] if rev_out else 'CONFLICT'}` (Human Review Required)."
                            )

                    proof_out = rev_out if (rev_out and rev_out["verdict"] == "SUPPORTED") else v_out
                    zoom_img = crop_evidence_region(turn["img_path"], proof_out["evidence_bbox"])
                    if zoom_img is not None:
                        st.caption("🔬 Zoomed Visual Proof from Document:")
                        st.image(zoom_img, width=280)

                    with st.expander("View 4-Signal Evidence Breakdown"):
                        render_signal_bars(proof_out["signal_scores"])
                st.markdown("---")

# =============================================================================
# TAB 2: ONE-CLICK DOCUMENT X-RAY + PDF TRUST CERTIFICATE
# =============================================================================
with tab_xray:
    st.markdown(
        "Upload any document or PDF and click **Run Document X-Ray**. Automatically identifies document type, "
        "extracts & verifies key fields, computes an overall **Document Trust Score**, and exports a **PDF Trust Certificate**."
    )
    uploaded_xray = st.file_uploader(
        "Upload Document for Automatic X-Ray Audit",
        type=["png", "jpg", "jpeg", "pdf"],
        key="xray_uploader",
    )

    if uploaded_xray is not None:
        xray_pages = load_document_pages(uploaded_xray, apply_blur=stress_blur)
        xray_page_idx = 0
        if len(xray_pages) > 1:
            xray_page_idx = st.selectbox(
                "Select PDF Page to X-Ray",
                range(len(xray_pages)),
                format_func=lambda i: f"Page {i + 1} of {len(xray_pages)}",
                key="xray_page_sel",
            )

        if st.button("🩻 Run One-Click Document X-Ray", type="primary"):
            if not api_key:
                st.error("Please add your Google AI Studio API Key in `.streamlit/secrets.toml` or the left sidebar.")
            else:
                img_path = xray_pages[xray_page_idx]
                with st.spinner("Extracting OCR + Layout & running VLM auto-extraction..."):
                    ocr_data = load_ocr_engine().extract(img_path)
                    vlm = LiveGeminiVLM(api_key=api_key, model_id=model_id)
                    xray_data = vlm.auto_xray_extract(img_path)

                fields = xray_data.get("fields", [])
                doc_type = xray_data.get("document_type", "Document")
                verified_rows = []
                boxes_to_draw = []

                for f in fields:
                    case_obj = {"question": f["question"], "claim": f["claim"], "field_type": f.get("field_type")}
                    v_out = verify_field_aware(case_obj, ocr_data, image_path=img_path)
                    verified_rows.append({
                        "Field Question": f["question"],
                        "Field Type": v_out["field_type"],
                        "VLM Claim": f["claim"],
                        "Verdict": v_out["verdict"],
                        "Confidence": f"{v_out['confidence']:.1%}",
                        "Reason": v_out["failure_reason"],
                    })
                    if v_out["evidence_bbox"]:
                        boxes_to_draw.append((v_out["evidence_bbox"], f"{v_out['field_type']}:{v_out['verdict']}", v_out["verdict"]))

                supported_cnt = sum(1 for r in verified_rows if r["Verdict"] == "SUPPORTED")
                trust_score = round((supported_cnt / len(verified_rows)) * 100, 1) if verified_rows else 0.0

                ann_xray = draw_boxes(img_path, boxes_to_draw, ocr_data["tokens"], show_ocr_overlay)
                ann_save_path = img_path + "_xray_ann.png"
                if ann_xray is not None:
                    ann_xray.save(ann_save_path)

                left_x, right_x = st.columns([1, 1.3])
                with left_x:
                    st.subheader(f"X-Ray Overlay ({doc_type} · Page {xray_page_idx + 1})")
                    if ann_xray:
                        st.image(ann_xray, use_container_width=True)

                with right_x:
                    st.subheader("Document Trust Summary")
                    m1, m2, m3 = st.columns(3)
                    m1.metric("Document Type", doc_type)
                    m2.metric("Overall Trust Score", f"{trust_score}%")
                    m3.metric("Verified Fields", f"{supported_cnt} / {len(verified_rows)}")

                    st.dataframe(pd.DataFrame(verified_rows), use_container_width=True, hide_index=True)

                    d_c1, d_c2 = st.columns(2)
                    with d_c1:
                        pdf_bytes = build_pdf_certificate(
                            uploaded_xray.name, doc_type, trust_score, verified_rows, ann_save_path
                        )
                        st.download_button(
                            "📜 Download PDF Trust Certificate",
                            data=pdf_bytes,
                            file_name=f"trust_certificate_{uploaded_xray.name}.pdf",
                            mime="application/pdf",
                        )
                    with d_c2:
                        st.download_button(
                            "⬇️ Download JSON Audit Report",
                            data=json.dumps({"document_type": doc_type, "page": xray_page_idx + 1, "trust_score": trust_score, "fields": verified_rows}, indent=2),
                            file_name=f"xray_audit_{uploaded_xray.name}.json",
                            mime="application/json",
                        )

# =============================================================================
# TAB 3: BATCH DOCUMENT AUDITOR
# =============================================================================
with tab_batch:
    st.markdown(
        "Upload **multiple documents at once** to run an automated batch audit on a target field "
        "(e.g., `What is the total amount?`) and export a **CSV / JSON Batch Report**."
    )
    batch_files = st.file_uploader(
        "Upload Multiple Documents (PNG / JPG / PDF)",
        type=["png", "jpg", "jpeg", "pdf"],
        accept_multiple_files=True,
        key="batch_uploader",
    )
    batch_q = st.text_input("Audit Question for All Documents in Batch", value="What is the total amount?", key="batch_q")

    if batch_files and st.button("📦 Run Batch Verification", type="primary"):
        if not api_key:
            st.error("Please add your Google AI Studio API Key in `.streamlit/secrets.toml` or the left sidebar.")
        else:
            extractor = load_ocr_engine()
            vlm = LiveGeminiVLM(api_key=api_key, model_id=model_id)
            batch_rows = []
            prog = st.progress(0, text="Auditing batch documents...")

            for idx, bf in enumerate(batch_files):
                p_paths = load_document_pages(bf, apply_blur=stress_blur, max_pages=1)
                b_img = p_paths[0]
                b_ocr = extractor.extract(b_img)
                raw_r = vlm.ask_raw(b_img, batch_q)
                ver_r = verify_field_aware({"question": batch_q, "claim": raw_r["answer"]}, b_ocr, image_path=b_img)

                batch_rows.append({
                    "Document": bf.name,
                    "Field Type": ver_r["field_type"],
                    "Raw VLM Answer": raw_r["answer"],
                    "Verdict": ver_r["verdict"],
                    "Confidence": round(ver_r["confidence"] * 100, 1),
                    "Matched OCR": ver_r["evidence_text"] or "None",
                    "Failure Reason": ver_r["failure_reason"],
                })
                prog.progress((idx + 1) / len(batch_files), text=f"Audited {idx + 1}/{len(batch_files)}: {bf.name}")

            bdf = pd.DataFrame(batch_rows)
            sup_rate = round((bdf["Verdict"] == "SUPPORTED").mean() * 100, 1)
            avg_conf = round(bdf["Confidence"].mean(), 1)

            bm1, bm2, bm3 = st.columns(3)
            bm1.metric("Documents Audited", len(bdf))
            bm2.metric("Batch Support Rate", f"{sup_rate}%")
            bm3.metric("Avg Confidence", f"{avg_conf}%")

            st.dataframe(bdf, use_container_width=True, hide_index=True)

            csv_bytes = bdf.to_csv(index=False).encode("utf-8")
            st.download_button(
                "⬇️ Download Batch Audit CSV",
                data=csv_bytes,
                file_name="batch_verification_audit.csv",
                mime="text/csv",
            )

# =============================================================================
# TAB 4: BENCHMARK EXPLORER (144 CORD CASES)
# =============================================================================
benchmark, ocr_db, report = load_benchmark_data()

with tab_bench:
    col_f1, col_f2 = st.columns([1, 2])
    with col_f1:
        filter_verdict = st.selectbox("Filter by Expected Verdict", ["ALL", "SUPPORTED", "CONFLICT", "INSUFFICIENT_EVIDENCE"])
    filtered = [c for c in benchmark if filter_verdict == "ALL" or c["expected_verdict"] == filter_verdict]
    with col_f2:
        case_labels = [f"{c['case_id']} | Claim: {c['claim']} | Source: {c['source']}" for c in filtered]
        selected_idx = st.selectbox("Select Benchmark Case", range(len(filtered)), format_func=lambda i: case_labels[i])

    case = filtered[selected_idx]
    sid = case["sample_id"]
    img_path = os.path.join("data", "raw", "cord", f"{sid}.png")
    ocr_data = ocr_db.get(sid, {})

    c_q, c_claim = st.columns(2)
    with c_q:
        live_question = st.text_input("Question", value=case["question"], key="bench_q")
    with c_claim:
        live_claim = st.text_input("VLM Claim (Edit to test live)", value=str(case["claim"]), key="bench_claim")

    live_case = {**case, "question": live_question, "claim": live_claim}
    out_raw = verify_raw_vlm(live_case, ocr_data, image_path=img_path)
    out_ocr = verify_ocr_only(live_case, ocr_data, image_path=img_path)
    out_uni = verify_uniform_fusion(live_case, ocr_data, image_path=img_path)
    out_ours = verify_field_aware(live_case, ocr_data, image_path=img_path)

    left_b, right_b = st.columns([1, 1.2])
    with left_b:
        boxes = [(out_ours["evidence_bbox"], out_ours["verdict"], out_ours["verdict"])] if out_ours["evidence_bbox"] else []
        st.image(draw_boxes(img_path, boxes, ocr_data.get("tokens", []), show_ocr_overlay), use_container_width=True)
        st.caption(f"Receipt ID: {sid} | Ground Truth: {case['ground_truth']}")

    with right_b:
        render_verdict_banner(out_ours)
        zoom_b = crop_evidence_region(img_path, out_ours["evidence_bbox"])
        if zoom_b is not None:
            st.caption("🔬 Zoomed Visual Proof:")
            st.image(zoom_b, width=260)
        render_signal_bars(out_ours["signal_scores"])
        st.dataframe(
            pd.DataFrame([
                {"Method": "Raw VLM", "Verdict": out_raw["verdict"], "Confidence": out_raw["confidence"], "Reason": out_raw["failure_reason"]},
                {"Method": "OCR-Only", "Verdict": out_ocr["verdict"], "Confidence": out_ocr["confidence"], "Reason": out_ocr["failure_reason"]},
                {"Method": "Uniform Fusion", "Verdict": out_uni["verdict"], "Confidence": out_uni["confidence"], "Reason": out_uni["failure_reason"]},
                {"Method": "Field-Aware (Ours)", "Verdict": out_ours["verdict"], "Confidence": out_ours["confidence"], "Reason": out_ours["failure_reason"]},
            ]),
            use_container_width=True,
            hide_index=True,
        )

# =============================================================================
# TAB 5: RESEARCH EVALUATION, 5-FIELD & CALIBRATION DASHBOARD
# =============================================================================
with tab_eval:
    total_n = report.get("total_cases", len(benchmark))
    st.subheader(f"1. Baseline Comparison ({total_n} Verification Cases · All 5 Field Types)")
    b_df = pd.DataFrame([
        {
            "Method": method,
            "Accuracy (%)": m["accuracy"],
            "Precision (%)": m["precision"],
            "Recall (%)": m["recall"],
            "Hallucination F1 (%)": m["hallucination_f1"],
            "False Rejection Rate (%)": m["false_rejection_rate"],
            "Calibration ECE (↓)": m["ece"],
            "Latency (ms)": m["avg_latency_ms"],
        }
        for method, m in report["baselines"].items()
    ])
    st.dataframe(b_df, use_container_width=True, hide_index=True)
    st.bar_chart(b_df.set_index("Method")[["Accuracy (%)", "Hallucination F1 (%)"]])

    st.markdown("---")
    c_f1, c_f2 = st.columns([1, 1.2])
    with c_f1:
        st.subheader("2. Per-Field-Type Accuracy (All 5 Types)")
        pf = report["baselines"]["Field-Aware Verifier (Ours)"]["per_field"]
        pf_df = pd.DataFrame([
            {"Field Type": k, "Samples": v["count"], "Accuracy (%)": v["accuracy"]}
            for k, v in pf.items()
        ])
        st.dataframe(pf_df, use_container_width=True, hide_index=True)
        st.bar_chart(pf_df.set_index("Field Type")[["Accuracy (%)"]])

    with c_f2:
        st.subheader("3. Learned Logistic / Platt Calibration")
        cal_info = report.get("learned_calibration")
        if cal_info:
            cc1, cc2 = st.columns(2)
            cc1.metric("Heuristic ECE", f"{cal_info['heuristic_ece']:.4f}")
            cc2.metric("Calibrated ECE (5-Fold CV)", f"{cal_info['calibrated_ece']:.4f}")
            curve_df = pd.DataFrame(cal_info["calibration_curve"])
            if not curve_df.empty:
                st.dataframe(curve_df, use_container_width=True, hide_index=True)
                st.line_chart(curve_df.set_index("bin")[["mean_confidence", "empirical_accuracy"]])

    st.markdown("---")
    col_ab, col_cm = st.columns([1.3, 1])
    with col_ab:
        st.subheader("4. Ablation Study (Signal Contributions)")
        a_df = pd.DataFrame([
            {"Configuration": cfg, "Accuracy (%)": m["accuracy"], "Hallucination F1 (%)": m["hallucination_f1"], "ECE (↓)": m["ece"]}
            for cfg, m in report["ablations"].items()
        ])
        st.dataframe(a_df, use_container_width=True, hide_index=True)
        st.bar_chart(a_df.set_index("Configuration")[["Accuracy (%)"]])

    with col_cm:
        st.subheader("5. 3-Way Confusion Matrix (Ours)")
        labels = report["labels"]
        cm = report["baselines"]["Field-Aware Verifier (Ours)"]["confusion_matrix"]
        st.dataframe(
            pd.DataFrame(cm, index=[f"True: {l}" for l in labels], columns=[f"Pred: {l}" for l in labels]),
            use_container_width=True,
        )