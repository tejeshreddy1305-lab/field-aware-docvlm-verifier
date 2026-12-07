import os
import pickle
import numpy as np
from src.verifier.feature_extractor import (
    FEATURE_NAMES,
    detect_field_type,
    extract_evidence_features,
)

MODEL_PATH = os.path.join("models", "trained_meta_verifier.pkl")
_CACHED_BUNDLE = None


def _load_model_bundle():
    global _CACHED_BUNDLE
    if _CACHED_BUNDLE is None and os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, "rb") as f:
            _CACHED_BUNDLE = pickle.load(f)
    return _CACHED_BUNDLE


def verify_ml_meta(case, ocr_data, image_path=None):
    """
    Runs real-time inference using the trained 21-feature Random Forest Meta-Verifier
    and returns calibrated probabilities, 4-signal summary scores, and top feature drivers.
    """
    claim = str(case.get("claim", "")).strip()
    question = str(case.get("question", "")).strip()
    field_type = case.get("field_type") or detect_field_type(question, claim)

    vec, best_tok = extract_evidence_features(case, ocr_data, image_path=image_path)
    bundle = _load_model_bundle()

    # Map the 21 raw features into the 4 human-readable evidence signal bars
    ocr_sig = float(max(vec[5], vec[6], vec[19])) * 0.8 + float(vec[8]) * 0.2
    layout_sig = float(max(0.0, 1.0 - vec[10])) if vec[9] > 0.5 else 0.45
    visual_sig = float(0.5 * vec[14] + 0.5 * vec[15])
    num_struct_sig = float(max(vec[17], vec[18], vec[19], vec[20]))

    if bundle is not None:
        clf = bundle["model"]
        labels = bundle["labels"]
        probs = clf.predict_proba(vec.reshape(1, -1))[0]
        pred_idx = int(np.argmax(probs))
        verdict = labels[pred_idx]
        confidence = round(float(probs[pred_idx]), 4)

        # Top contributing evidence features for explainability
        importances = clf.feature_importances_
        active_scores = [(FEATURE_NAMES[i], round(float(vec[i] * importances[i]), 4)) for i in range(len(FEATURE_NAMES)) if vec[i] > 0]
        active_scores.sort(key=lambda x: x[1], reverse=True)
        top_drivers = [f"{name} ({score:.3f})" for name, score in active_scores[:3]]
    else:
        verdict = "INSUFFICIENT_EVIDENCE"
        confidence = 0.50
        top_drivers = ["Model file not found"]

    if verdict == "SUPPORTED":
        reason = "ML_MULTI_SIGNAL_VERIFIED"
    elif verdict == "CONFLICT":
        if ocr_sig < 0.45:
            reason = "OCR_VALUE_MISMATCH"
        elif layout_sig < 0.50:
            reason = "SPATIAL_ANCHOR_CONFLICT"
        else:
            reason = "STRUCTURAL_OR_NUMERIC_CONFLICT"
    else:
        reason = "INSUFFICIENT_DOCUMENT_EVIDENCE"

    return {
        "verdict": verdict,
        "confidence": confidence,
        "field_type": field_type,
        "failure_reason": reason,
        "evidence_bbox": best_tok["bbox"] if (best_tok and ocr_sig >= 0.40) else None,
        "evidence_text": best_tok["text"] if (best_tok and ocr_sig >= 0.40) else "",
        "top_feature_drivers": top_drivers,
        "signal_scores": {
            "ocr": round(min(1.0, ocr_sig), 4),
            "layout": round(min(1.0, layout_sig), 4),
            "visual": round(min(1.0, visual_sig), 4),
            "numeric_structural": round(min(1.0, num_struct_sig), 4),
        },
    }