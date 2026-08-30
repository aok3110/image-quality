import json
import os
import cv2
import numpy as np
import joblib

import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "ml"))
from features import extract_features, feature_vector, FEATURE_NAMES

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models")

_quality_clf = joblib.load(os.path.join(MODEL_DIR, "quality_classifier.joblib"))
_issue_clfs = joblib.load(os.path.join(MODEL_DIR, "issue_classifiers.joblib"))
with open(os.path.join(MODEL_DIR, "feature_names.json")) as f:
    _feature_names = json.load(f)

ISSUE_TYPES = list(_issue_clfs.keys())



EXPLAIN_RULES = {
    "blur": [
        ("sharpness", False, lambda v: f"Laplacian sharpness is low ({v:.1f}); edges are not well defined."),
    ],
    "underexposure": [
        ("brightness", False, lambda v: f"Mean brightness is low ({v:.1f}/255)."),
        ("underexposed_frac", True, lambda v: f"{v*100:.1f}% of pixels are near-black (shadow clipping)."),
    ],
    "overexposure": [
        ("brightness", True, lambda v: f"Mean brightness is high ({v:.1f}/255)."),
        ("overexposed_frac", True, lambda v: f"{v*100:.1f}% of pixels are near-white (highlight clipping)."),
    ],
    "noise": [
        ("noise_std", True, lambda v: f"High-frequency residual noise std is elevated ({v:.2f})."),
    ],
    "corruption": [
        ("block_artifact_score", True, lambda v: f"Block-boundary artifact ratio is elevated ({v:.2f}), suggesting heavy compression or corruption."),
    ],
}

MIN_CONFIDENCE_TO_REPORT = 0.5


def _severity_from_confidence(conf: float) -> str:
    if conf >= 0.85:
        return "high"
    if conf >= 0.65:
        return "medium"
    return "low"


def analyze_image_bgr(img_bgr: np.ndarray) -> dict:
    feat = extract_features(img_bgr)
    x = feature_vector(feat).reshape(1, -1)

    quality_label = _quality_clf.predict(x)[0]
    quality_proba = _quality_clf.predict_proba(x)[0]
    label_classes = list(_quality_clf.classes_)
    label_conf = float(quality_proba[label_classes.index(quality_label)])




    score_weights = {"ACCEPTABLE": 100, "DEGRADED": 55, "DEFECTIVE": 15}
    quality_score = int(round(sum(
        quality_proba[label_classes.index(lbl)] * w for lbl, w in score_weights.items()
    )))

    issues = []
    for issue in ISSUE_TYPES:
        clf = _issue_clfs[issue]
        proba = clf.predict_proba(x)[0]
        classes = list(clf.classes_)
        conf = float(proba[classes.index(1)]) if 1 in classes else 0.0
        if conf >= MIN_CONFIDENCE_TO_REPORT:
            reasons = []
            for fname, higher_is_worse, desc_fn in EXPLAIN_RULES.get(issue, []):
                reasons.append(desc_fn(feat[fname]))
            issues.append({
                "type": issue,
                "severity": _severity_from_confidence(conf),
                "confidence": round(conf, 3),
                "explanation": " ".join(reasons),
            })

    issues.sort(key=lambda i: -i["confidence"])

    explanation = {
        "quality_label_confidence": round(label_conf, 3),
        "quality_label_probabilities": {
            lbl: round(float(p), 3) for lbl, p in zip(label_classes, quality_proba)
        },
        "key_statistics": {
            "sharpness": round(feat["sharpness"], 2),
            "brightness": round(feat["brightness"], 2),
            "contrast": round(feat["contrast"], 2),
            "noise_std": round(feat["noise_std"], 2),
            "entropy": round(feat["entropy"], 3),
            "saturation": round(feat["saturation"], 2),
            "edge_density": round(feat["edge_density"], 4),
            "overexposed_frac": round(feat["overexposed_frac"], 4),
            "underexposed_frac": round(feat["underexposed_frac"], 4),
            "colorfulness": round(feat["colorfulness"], 2),
            "block_artifact_score": round(feat["block_artifact_score"], 3),
        },
        "method": (
            "Hybrid approach: interpretable image-quality features (sharpness via "
            "Laplacian variance, brightness/contrast, high-frequency noise residual, "
            "exposure clipping fractions, colorfulness, entropy, and a JPEG block-"
            "artifact estimate) are computed classically with OpenCV, then fed into a "
            "RandomForest classifier for overall quality and one RandomForest per issue "
            "type, trained on labeled synthetic degradations of real photographs."
        ),
    }

    return {
        "quality_score": quality_score,
        "quality_label": str(quality_label),
        "issues": issues,
        "image_stats": {
            "width": feat["width"],
            "height": feat["height"],
        },
        "explanation": explanation,
        "_raw_features": {k: feat[k] for k in FEATURE_NAMES},
    }


def analyze_image_bytes(image_bytes: bytes) -> dict:
    arr = np.frombuffer(image_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode image. File may be corrupted or not a supported image format.")
    return analyze_image_bgr(img)
