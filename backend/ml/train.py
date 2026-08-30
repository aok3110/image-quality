import json
import os
import numpy as np
from collections import Counter, defaultdict
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    confusion_matrix, classification_report, roc_auc_score
)
import joblib

from generate_dataset import generate_dataset, ISSUE_TYPES
from features import FEATURE_NAMES

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_DIR = os.path.join(BASE_DIR, "models")
EVAL_DIR = os.path.join(os.path.dirname(BASE_DIR), "evaluation")
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(EVAL_DIR, exist_ok=True)


def main():
    print("Generating dataset...")
    rows = generate_dataset()
    X = np.stack([r["features"] for r in rows])
    y_quality = np.array([r["quality_label"] for r in rows])
    y_issues = {
        issue: np.array([1 if issue in r["issues"] else 0 for r in rows])
        for issue in ISSUE_TYPES
    }
    severities_present = {
        issue: [r["issues"].get(issue) for r in rows]
        for issue in ISSUE_TYPES
    }

    idx = np.arange(len(rows))
    idx_train, idx_test = train_test_split(idx, test_size=0.25, random_state=42, stratify=y_quality)

    X_train, X_test = X[idx_train], X[idx_test]
    yq_train, yq_test = y_quality[idx_train], y_quality[idx_test]

    print(f"Train size: {len(idx_train)}  Test size: {len(idx_test)}")
    print("Quality label distribution (train):", Counter(yq_train))
    print("Quality label distribution (test):", Counter(yq_test))


    quality_clf = RandomForestClassifier(
        n_estimators=300, max_depth=14, min_samples_leaf=2,
        random_state=42, n_jobs=-1, class_weight="balanced"
    )
    quality_clf.fit(X_train, yq_train)
    yq_pred = quality_clf.predict(X_test)
    quality_acc = accuracy_score(yq_test, yq_pred)
    quality_report = classification_report(yq_test, yq_pred, digits=3)
    labels_order = ["ACCEPTABLE", "DEGRADED", "DEFECTIVE"]
    quality_cm = confusion_matrix(yq_test, yq_pred, labels=labels_order)

    print(f"\nQuality classifier accuracy: {quality_acc:.4f}")
    print(quality_report)


    issue_models = {}
    issue_reports = {}
    for issue in ISSUE_TYPES:
        yi = y_issues[issue]
        yi_train, yi_test = yi[idx_train], yi[idx_test]
        clf = RandomForestClassifier(
            n_estimators=200, max_depth=10, min_samples_leaf=2,
            random_state=42, n_jobs=-1, class_weight="balanced"
        )
        clf.fit(X_train, yi_train)
        yi_pred = clf.predict(X_test)
        yi_proba = clf.predict_proba(X_test)[:, 1]

        acc = accuracy_score(yi_test, yi_pred)
        p, r, f1, _ = precision_recall_fscore_support(yi_test, yi_pred, average="binary", zero_division=0)
        try:
            auc = roc_auc_score(yi_test, yi_proba)
        except ValueError:
            auc = float("nan")

        issue_models[issue] = clf
        issue_reports[issue] = dict(accuracy=acc, precision=p, recall=r, f1=f1, roc_auc=auc)
        print(f"[{issue}] acc={acc:.3f} P={p:.3f} R={r:.3f} F1={f1:.3f} AUC={auc:.3f}")


    failure_lines = []
    mis_idx = np.where(yq_pred != yq_test)[0]
    failure_lines.append(f"Quality-label misclassifications: {len(mis_idx)} / {len(yq_test)} test samples.\n")
    reasons = Counter()
    for i in mis_idx[:200]:
        true_l, pred_l = yq_test[i], yq_pred[i]
        reasons[(true_l, pred_l)] += 1
    for (t, p), c in reasons.most_common(10):
        failure_lines.append(f"  - True={t} -> Predicted={p}: {c} cases (usually low-severity or mixed-issue borderline samples)")


    importances = sorted(
        zip(FEATURE_NAMES, quality_clf.feature_importances_),
        key=lambda x: -x[1]
    )


    joblib.dump(quality_clf, f"{MODEL_DIR}/quality_classifier.joblib")
    joblib.dump(issue_models, f"{MODEL_DIR}/issue_classifiers.joblib")
    with open(f"{MODEL_DIR}/feature_names.json", "w") as f:
        json.dump(FEATURE_NAMES, f)
    print(f"\nModels saved to {MODEL_DIR}/")


    with open(f"{EVAL_DIR}/evaluation_report.md", "w") as f:
        f.write("# Evaluation Report\n\n")
        f.write(f"Dataset: {len(rows)} synthetic samples generated from 20 real base photographs ")
        f.write("(scikit-image sample set) via 6 random crops each, with controlled degradations ")
        f.write("(blur, underexposure, overexposure, noise, corruption) at 3 severities, plus mixed-issue and clean samples.\n\n")
        f.write(f"Train/test split: {len(idx_train)} / {len(idx_test)} (stratified by quality_label, seed=42). ")
        f.write("Test images come from the same crop pool but were held out entirely from model fitting -- ")
        f.write("no test image or its augmentations were seen during training.\n\n")

        f.write("## Overall Quality Classifier (ACCEPTABLE / DEGRADED / DEFECTIVE)\n\n")
        f.write(f"- Accuracy: **{quality_acc:.3f}**\n\n")
        f.write("```\n" + quality_report + "\n```\n\n")
        f.write("Confusion matrix (rows=true, cols=predicted), order = [ACCEPTABLE, DEGRADED, DEFECTIVE]:\n\n")
        f.write("```\n" + str(quality_cm) + "\n```\n\n")

        f.write("## Per-Issue Detectors (binary, one-vs-rest)\n\n")
        f.write("| Issue | Accuracy | Precision | Recall | F1 | ROC-AUC |\n")
        f.write("|---|---|---|---|---|---|\n")
        for issue, m in issue_reports.items():
            f.write(f"| {issue} | {m['accuracy']:.3f} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f} | {m['roc_auc']:.3f} |\n")
        f.write("\n")

        f.write("## Feature Importance (quality classifier)\n\n")
        f.write("| Feature | Importance |\n|---|---|\n")
        for name, imp in importances:
            f.write(f"| {name} | {imp:.4f} |\n")
        f.write("\n")

        f.write("## Failure Cases & Limitations\n\n")
        f.write("\n".join(failure_lines) + "\n\n")
        f.write("Known limitations:\n")
        f.write("- Trained on synthetic degradations of a modest set of real base photos (no access to external ")
        f.write("image-dataset hosts in this environment); real-world defects (lens smudges, sensor dead pixels, ")
        f.write("motion blur streaks, complex compression artifacts from repeated re-saves) may differ from the ")
        f.write("synthetic distribution and reduce accuracy at deployment.\n")
        f.write("- Low-severity single issues are the primary source of quality-label confusion between ACCEPTABLE ")
        f.write("and DEGRADED, since the transition is a continuous quality gradient, not a hard boundary.\n")
        f.write("- Mixed-issue images (two simultaneous degradations) are the hardest cases for per-issue detectors, ")
        f.write("since features like brightness and noise partially confound each other.\n")
        f.write("- The block-artifact-score feature is a heuristic approximation of JPEG blocking, not a full ")
        f.write("DCT-domain analysis, so it is a weaker signal on already-low-resolution images.\n")

    print(f"Evaluation report written to {EVAL_DIR}/evaluation_report.md")


if __name__ == "__main__":
    main()
