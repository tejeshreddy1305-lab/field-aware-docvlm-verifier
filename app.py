import os
import re
import sys
import tempfile
import cv2
import fitz  # PyMuPDF
import streamlit as st
from PIL import Image

sys.path.append(os.path.abspath("."))
from src.evidence.ocr_layout import OCRLayoutExtractor
from src.vlm.live_vlm import LiveGeminiVLM
from src.verifier.specialized_engine import (
    analyze_document_structure,
    load_specialized_models,
    verify_with_specialized_middleware,
)

st.set_page_config(
    page_title="DocVLM TrustShield",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean Corporate AI Styling (Deep Midnight Navy + Electric Cyan)
st.markdown(
    """
    <style>
    .stApp { background-color: #0B1120; color: #F8FAFC; }
    section[data-testid="stSidebar"] { background-color: #0F172A; border-right: 1px solid #1E293B; }
    .trust-card {
        background: linear-gradient(145deg, #111827, #0F172A);
        border: 1px solid #1E293B;
        border-radius: 14px;
        padding: 18px 20px;
        margin-top: 8px;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.35);
    }
    .answer-hero {
        font-size: 1.35rem;
        font-weight: 700;
        color: #38BDF8;
        margin-bottom: 10px;
    }
    .badge-ok {
        background-color: rgba(16, 185, 129, 0.15);
        color: #34D399;
        border: 1px solid #059669;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-bad {
        background-color: rgba(239, 68, 68, 0.15);
        color: #F87171;
        border: 1px solid #DC2626;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .badge-warn {
        background-color: rgba(245, 158, 11, 0.15);
        color: #FBBF24;
        border: 1px solid #D97706;
        padding: 3px 10px;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
    }
    .meta-pill {
        display: inline-block;
        background-color: #1E293B;
        color: #CBD5E1;
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.82rem;
        margin-right: 8px;
        margin-top: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_ocr_engine():
    return OCRLayoutExtractor()


def get_api_key():
    try:
        key = st.secrets.get("GEMINI_API_KEY", "")
        if key:
            return key
    except Exception:
        pass
    return os.environ.get("GEMINI_API_KEY", "")


def load_pages_from_upload(uploaded_file, max_pages=6):
    paths = []
    if uploaded_file.name.lower().endswith(".pdf"):
        doc = fitz.open(stream=uploaded_file.getvalue(), filetype="pdf")
        for i in range(min(len(doc), max_pages)):
            with tempfile.NamedTemporaryFile(delete=False, suffix=f"_p{i+1}.png") as tmp:
                p = tmp.name
            doc[i].get_pixmap(dpi=200).save(p)
            paths.append(p)
        doc.close()
    else:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            p = tmp.name
        Image.open(uploaded_file).convert("RGB").save(p)
        paths.append(p)
    return paths


def route_pdf_page(question, pages_ocr):
    if len(pages_ocr) == 1:
        return 0
    words = [w for w in re.findall(r"[a-zA-Z0-9]{3,}", question.lower()) if w not in {"what", "the", "this", "from"}]
    if not words:
        return 0
    best_i, best_h = 0, -1
    for i, ocr in enumerate(pages_ocr):
        txt = " ".join(t["text"].lower() for t in ocr.get("tokens", []))
        hits = sum(1 for w in words if w in txt)
        if hits > best_h:
            best_h = hits
            best_i = i
    return best_i


def render_annotated_doc(image_path, bbox=None, verdict="SUPPORTED", struct_info=None, show_structure=False):
    img = cv2.imread(image_path)
    if img is None:
        return None
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if show_structure and struct_info:
        for lx1, ly1, lx2, ly2 in struct_info.get("logo_boxes", []):
            cv2.rectangle(rgb, (lx1, ly1), (lx2, ly2), (6, 182, 212), 2)

    if bbox:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        color = (16, 185, 129) if verdict == "SUPPORTED" else (239, 68, 68)
        cv2.rectangle(rgb, (x1 - 5, y1 - 5), (x2 + 5, y2 + 5), color, 4)

    return Image.fromarray(rgb)


def get_evidence_crop(image_path, bbox, pad=26):
    if not image_path or not bbox or not os.path.exists(image_path):
        return None
    img = cv2.imread(image_path)
    if img is None:
        return None
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox]
    crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(w, x2 + pad)]
    if crop.size == 0:
        return None
    return Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))


# =============================================================================
# MINIMALIST SIDEBAR
# =============================================================================
with st.sidebar:
    st.markdown("## 🛡️ TrustShield AI")
    st.caption("Post-Hoc Field-Aware VLM Verification")

    if st.button("➕ New Document Session", use_container_width=True):
        for k in ["doc_sig", "pages", "pages_ocr", "pages_struct", "active_page", "messages"]:
            st.session_state.pop(k, None)
        st.rerun()

    st.markdown("---")
    uploaded_file = st.file_uploader(
        "Attach Document (PDF, PNG, JPG)",
        type=["pdf", "png", "jpg", "jpeg"],
    )

    api_key = get_api_key()
    if not api_key:
        api_key = st.text_input("Gemini API Key", type="password")

    model_id = st.selectbox(
        "Base Vision-Language Model",
        ["gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-hydrogen"],
        index=0,
    )
    show_shapes = st.toggle("Highlight Detected Shapes & Logos", value=True)

    bundle = load_specialized_models()
    if bundle:
        with st.expander("📊 Specialized Middleware Models"):
            for ft, m in bundle["metrics"].items():
                st.caption(f"**{ft}**: {m['accuracy']}% CV Acc")

# =============================================================================
# MAIN UNIFIED WORKSPACE
# =============================================================================
if uploaded_file is None:
    st.markdown("<br><br>", unsafe_allow_html=True)
    st.markdown(
        "<h1 style='text-align:center; color:#F8FAFC;'>Verify Any Document Claim With Grounded Proof</h1>"
        "<p style='text-align:center; color:#94A3B8; font-size:1.05rem;'>"
        "Attach a receipt, invoice, form, or certificate in the left sidebar to inspect edges, shapes, "
        "arithmetic, and field-level trust scores.</p>",
        unsafe_allow_html=True,
    )
else:
    sig = f"{uploaded_file.name}_{uploaded_file.size}"
    if st.session_state.get("doc_sig") != sig:
        pages = load_pages_from_upload(uploaded_file)
        pages_ocr, pages_struct = [], []
        with st.spinner("Analyzing edges, shapes, logos, lines & OCR layout..."):
            ocr_eng = get_ocr_engine()
            for p in pages:
                ev = ocr_eng.extract(p)
                pages_ocr.append(ev)
                pages_struct.append(analyze_document_structure(p, ev["tokens"]))
        st.session_state["doc_sig"] = sig
        st.session_state["pages"] = pages
        st.session_state["pages_ocr"] = pages_ocr
        st.session_state["pages_struct"] = pages_struct
        st.session_state["active_page"] = 0
        st.session_state["messages"] = []

    pages = st.session_state["pages"]
    pages_ocr = st.session_state["pages_ocr"]
    pages_struct = st.session_state["pages_struct"]

    col_preview, col_chat = st.columns([1.05, 1.45], gap="large")

    # Left Column: Clean Document Preview
    with col_preview:
        if len(pages) > 1:
            st.session_state["active_page"] = st.selectbox(
                "Document Page",
                range(len(pages)),
                index=st.session_state["active_page"],
                format_func=lambda i: f"Page {i + 1} of {len(pages)}",
            )
        p_idx = st.session_state["active_page"]
        last_box, last_verd = None, "SUPPORTED"
        if st.session_state["messages"]:
            last_res = st.session_state["messages"][-1]["result"]
            if st.session_state["messages"][-1]["page_idx"] == p_idx:
                last_box = last_res["evidence_bbox"]
                last_verd = last_res["verdict"]

        preview_img = render_annotated_doc(
            pages[p_idx], last_box, last_verd, pages_struct[p_idx], show_structure=show_shapes
        )
        st.image(preview_img, use_container_width=True)
        st_inf = pages_struct[p_idx]
        st.caption(
            f"Structural Perception: Edges {st_inf['edges_density']*100:.1f}% · "
            f"Lines {st_inf['h_lines']}H/{st_inf['v_lines']}V · Shapes/Logos {len(st_inf['logo_boxes'])}"
        )

    # Right Column: Pure Conversational Verification Stream
    with col_chat:
        for msg in st.session_state["messages"]:
            with st.chat_message("user"):
                st.write(msg["question"])

            res = msg["result"]
            with st.chat_message("assistant"):
                badge_cls = (
                    "badge-ok" if res["verdict"] == "SUPPORTED"
                    else ("badge-bad" if res["verdict"] == "CONFLICT" else "badge-warn")
                )
                arith_html = (
                    f"<div style='color:#34D399; font-size:0.85rem; margin-top:6px;'>🧮 Arithmetic Verified: {res['arithmetic_proof']}</div>"
                    if res["arithmetic_proof"] else ""
                )
                ev_text = res["evidence_text"] if res["evidence_text"] else "No matching document evidence"

                st.markdown(
                    f"""
                    <div class="trust-card">
                        <div style="display:flex; justify-content:space-between; align-items:center;">
                            <span class="{badge_cls}">{res['verdict']}</span>
                            <span style="color:#94A3B8; font-size:0.82rem;">Field Model: <b>{res['field_type']}</b></span>
                        </div>
                        <div class="answer-hero" style="margin-top:10px;">{res['answer']}</div>
                        <div>
                            <span class="meta-pill">🛡️ Trust Score: <b>{res['trust_score']}%</b></span>
                            <span class="meta-pill">🎯 Confidence: <b>{res['confidence']}%</b></span>
                            <span class="meta-pill">🔍 Evidence: <b>{ev_text}</b></span>
                        </div>
                        {arith_html}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                crop = get_evidence_crop(pages[msg["page_idx"]], res["evidence_bbox"])
                if crop is not None:
                    st.caption("Visual Evidence Crop:")
                    st.image(crop, width=240)

        prompt = st.chat_input("Ask anything about this document (e.g., Amount, First & Last Name, Logo, Date)...")
        if prompt:
            if not api_key:
                st.error("Please enter your Gemini API Key in the left sidebar.")
            else:
                target_p = route_pdf_page(prompt, pages_ocr)
                st.session_state["active_page"] = target_p
                with st.spinner("Extracting & verifying through specialized field middleware..."):
                    vlm = LiveGeminiVLM(api_key=api_key, model_id=model_id)
                    raw_out = vlm.ask_raw(pages[target_p], prompt)
                    res = verify_with_specialized_middleware(
                        prompt, raw_out["answer"], pages_ocr[target_p], image_path=pages[target_p]
                    )
                st.session_state["messages"].append({
                    "question": prompt,
                    "page_idx": target_p,
                    "result": res,
                })
                st.rerun()