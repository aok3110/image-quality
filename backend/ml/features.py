"""
Engineered image-quality feature extraction.

These features are the interpretable backbone of the hybrid approach:
classical, well-understood image statistics are computed here, and a
learned model (RandomForest, see train.py) maps combinations of these
features to quality labels / issue types. Keeping features interpretable
also powers the explainability layer in the API (we report which
features triggered which issue).
"""
import cv2
import numpy as np


FEATURE_NAMES = [
    "sharpness",
    "brightness",
    "contrast",
    "noise_std",
    "entropy",
    "saturation",
    "edge_density",
    "overexposed_frac",
    "underexposed_frac",
    "colorfulness",
    "block_artifact_score",
    "aspect_log",
]


def _entropy(gray):
    hist = cv2.calcHist([gray], [0], None, [256], [0, 256]).flatten()
    p = hist / (hist.sum() + 1e-8)
    p = p[p > 0]
    return float(-np.sum(p * np.log2(p)))


def _block_artifact_score(gray):
    """
    Rough estimate of 8x8 JPEG block boundary artifacts: compares mean
    absolute gradient at block boundaries (multiples of 8px) to gradient
    elsewhere. Heavily corrupted / over-compressed images show a spike.
    """
    gray = gray.astype(np.float32)
    gx = np.abs(np.diff(gray, axis=1))
    gx_w = gx.shape[1]
    cols = np.arange(7, gx_w, 8)
    if len(cols) < 2:
        return 0.0
    boundary = gx[:, cols].mean()
    non_boundary_mask = np.ones(gx_w, dtype=bool)
    non_boundary_mask[cols] = False
    if non_boundary_mask.sum() == 0:
        return 0.0
    non_boundary = gx[:, non_boundary_mask].mean()
    return float(boundary / (non_boundary + 1e-6))


def extract_features(img_bgr: np.ndarray) -> dict:
    """
    img_bgr: HxWx3 uint8 BGR image (as read by cv2.imread / cv2.imdecode)
    Returns a dict of named scalar features.
    """
    if img_bgr is None or img_bgr.size == 0:
        raise ValueError("Empty or undecodable image")

    if img_bgr.ndim == 2:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_GRAY2BGR)
    if img_bgr.shape[2] == 4:
        img_bgr = cv2.cvtColor(img_bgr, cv2.COLOR_BGRA2BGR)

    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)


    max_dim = 800
    scale = min(1.0, max_dim / max(h, w))
    if scale < 1.0:
        gray_n = cv2.resize(gray, (int(w * scale), int(h * scale)))
    else:
        gray_n = gray

    lap = cv2.Laplacian(gray, cv2.CV_64F)
    sharpness = float(lap.var())

    brightness = float(gray.mean())
    contrast = float(gray.std())

    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    residual = gray.astype(np.float32) - blur.astype(np.float32)
    noise_std = float(residual.std())

    entropy = _entropy(gray)

    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    saturation = float(hsv[:, :, 1].mean())

    edges = cv2.Canny(gray_n, 100, 200)
    edge_density = float(edges.mean() / 255.0)

    overexposed_frac = float((gray >= 250).mean())
    underexposed_frac = float((gray <= 5).mean())

    b, g, r = cv2.split(img_bgr.astype(np.float32))
    rg = r - g
    yb = 0.5 * (r + g) - b
    colorfulness = float(
        np.sqrt(rg.std() ** 2 + yb.std() ** 2)
        + 0.3 * np.sqrt(rg.mean() ** 2 + yb.mean() ** 2)
    )

    block_artifact_score = _block_artifact_score(gray_n)

    aspect_log = float(np.log((w + 1e-6) / (h + 1e-6)))

    return {
        "sharpness": sharpness,
        "brightness": brightness,
        "contrast": contrast,
        "noise_std": noise_std,
        "entropy": entropy,
        "saturation": saturation,
        "edge_density": edge_density,
        "overexposed_frac": overexposed_frac,
        "underexposed_frac": underexposed_frac,
        "colorfulness": colorfulness,
        "block_artifact_score": block_artifact_score,
        "aspect_log": aspect_log,
        "width": int(w),
        "height": int(h),
    }


def feature_vector(feat: dict) -> np.ndarray:
    return np.array([feat[name] for name in FEATURE_NAMES], dtype=np.float32)
