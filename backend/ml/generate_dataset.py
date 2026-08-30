import io
import random
import numpy as np
import cv2
from PIL import Image
import skimage.data as skdata

from features import extract_features, feature_vector, FEATURE_NAMES

RNG = random.Random(42)
NP_RNG = np.random.default_rng(42)

BASE_IMAGE_NAMES = [
    "astronaut", "camera", "coffee", "chelsea", "coins", "hubble_deep_field",
    "immunohistochemistry", "moon", "page", "rocket", "retina", "horse",
    "brick", "colorwheel", "grass", "gravel", "logo", "text", "cell", "clock",
]

CROPS_PER_IMAGE = 6
CROP_SIZE = 256


def _to_bgr(img):
    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)
    if img.shape[2] == 4:
        img = img[:, :, :3]
    return cv2.cvtColor(img.astype(np.uint8), cv2.COLOR_RGB2BGR)


def load_base_images():
    bases = []
    for name in BASE_IMAGE_NAMES:
        img = getattr(skdata, name)()
        bases.append(_to_bgr(img))
    return bases


def random_crop(img, size=CROP_SIZE):
    h, w = img.shape[:2]
    if h < size or w < size:
        scale = size / min(h, w) * 1.05
        img = cv2.resize(img, (int(w * scale) + 1, int(h * scale) + 1))
        h, w = img.shape[:2]
    y = RNG.randint(0, h - size)
    x = RNG.randint(0, w - size)
    crop = img[y:y + size, x:x + size].copy()
    if RNG.random() < 0.5:
        crop = cv2.flip(crop, 1)
    return crop




def deg_clean(img):
    return img.copy()


def deg_blur(img, severity):
    k = {"low": 5, "medium": 11, "high": 21}[severity]
    sigma = {"low": 1.2, "medium": 3.0, "high": 6.0}[severity]
    return cv2.GaussianBlur(img, (k, k), sigma)


def deg_underexposure(img, severity):
    factor = {"low": 0.55, "medium": 0.35, "high": 0.15}[severity]
    out = img.astype(np.float32) * factor
    return np.clip(out, 0, 255).astype(np.uint8)


def deg_overexposure(img, severity):
    factor = {"low": 1.6, "medium": 2.2, "high": 3.2}[severity]
    offset = {"low": 20, "medium": 45, "high": 80}[severity]
    out = img.astype(np.float32) * factor + offset
    return np.clip(out, 0, 255).astype(np.uint8)


def deg_noise(img, severity):
    sigma = {"low": 12, "medium": 28, "high": 50}[severity]
    noise = NP_RNG.normal(0, sigma, img.shape)
    out = img.astype(np.float32) + noise
    return np.clip(out, 0, 255).astype(np.uint8)


def deg_corruption(img, severity):
    quality = {"low": 15, "medium": 6, "high": 2}[severity]
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    out = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    if severity in ("medium", "high"):
        h, w = out.shape[:2]
        n_blocks = {"medium": 1, "high": 3}[severity]
        for _ in range(n_blocks):
            bw, bh = RNG.randint(w // 8, w // 3), RNG.randint(h // 8, h // 3)
            x0, y0 = RNG.randint(0, w - bw), RNG.randint(0, h - bh)
            out[y0:y0 + bh, x0:x0 + bw] = NP_RNG.integers(0, 255, (bh, bw, 3), dtype=np.uint8)
    return out


DEGRADATIONS = {
    "blur": deg_blur,
    "underexposure": deg_underexposure,
    "overexposure": deg_overexposure,
    "noise": deg_noise,
    "corruption": deg_corruption,
}

ISSUE_TYPES = list(DEGRADATIONS.keys())
SEVERITIES = ["low", "medium", "high"]


def severity_to_quality_penalty(severity):
    return {"low": 15, "medium": 35, "high": 65}[severity]


def build_sample(base_img, plan):
    """
    plan: list of (issue_type, severity) tuples applied in sequence (mixed
    cases use 2 issues).
    Returns (image, issues_dict, quality_score, quality_label)
    """
    img = base_img.copy()
    issues = {}
    penalty = 0
    for issue_type, severity in plan:
        img = DEGRADATIONS[issue_type](img, severity)
        issues[issue_type] = severity
        penalty += severity_to_quality_penalty(severity)

    quality_score = int(np.clip(100 - penalty + RNG.randint(-4, 4), 0, 100))
    if not issues:
        quality_label = "ACCEPTABLE"
    elif quality_score >= 70:
        quality_label = "ACCEPTABLE"
    elif quality_score >= 40:
        quality_label = "DEGRADED"
    else:
        quality_label = "DEFECTIVE"
    return img, issues, quality_score, quality_label


def generate_dataset(save_samples_dir=None, n_sample_images_to_save=12):
    bases = load_base_images()
    patches = []
    for base in bases:
        for _ in range(CROPS_PER_IMAGE):
            patches.append(random_crop(base))

    rows = []
    saved = 0
    for patch in patches:

        plans = [[]]

        for issue in ISSUE_TYPES:
            for sev in SEVERITIES:
                plans.append([(issue, sev)])

        for _ in range(2):
            two = RNG.sample(ISSUE_TYPES, 2)
            plan = [(two[0], RNG.choice(SEVERITIES)), (two[1], RNG.choice(SEVERITIES))]
            plans.append(plan)

        for plan in plans:
            img, issues, score, label = build_sample(patch, plan)
            feat = extract_features(img)
            row = {
                "features": feature_vector(feat),
                "quality_score": score,
                "quality_label": label,
                "issues": issues,
            }
            rows.append(row)

            if save_samples_dir and saved < n_sample_images_to_save and RNG.random() < 0.15:
                fname = f"{save_samples_dir}/sample_{saved:02d}_{label}_{'-'.join(issues.keys()) or 'clean'}.jpg"
                cv2.imwrite(fname, img)
                saved += 1

    RNG.shuffle(rows)
    return rows


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    rows = generate_dataset(save_samples_dir=os.path.join(base_dir, "sample_images"))
    print(f"Generated {len(rows)} samples")
    from collections import Counter
    print(Counter(r["quality_label"] for r in rows))
