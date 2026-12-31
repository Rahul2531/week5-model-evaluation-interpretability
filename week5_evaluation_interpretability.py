"""
Week 5 Task: Model Evaluation, Validation, and Interpretability
Fully annotated Python script demonstrating:
1. Repeated Stratified K-Fold Cross-Validation & Bootstrapping CIs
2. Advanced Metrics: Confusion Matrix, ROC-AUC Curve, Classification Report
3. Feature Importance (Permutation Importance)
4. Model Interpretability: SHAP (global) and LIME (local)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.inspection import permutation_importance

# Optional XAI libraries (install via: pip install shap lime)
import shap
from lime.lime_tabular import LimeTabularExplainer


def evaluate_cross_validation(pipeline, X_train, y_train, n_splits=5, n_repeats=3):
    """Run Repeated Stratified K-Fold CV to check model stability."""
    rskf = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=42)
    f1_scores = cross_val_score(pipeline, X_train, y_train, cv=rskf, scoring="f1_weighted", n_jobs=-1)
    auc_scores = cross_val_score(pipeline, X_train, y_train, cv=rskf, scoring="roc_auc", n_jobs=-1)
    print(f"Repeated CV F1-weighted: {f1_scores.mean():.4f} +/- {f1_scores.std():.4f}")
    print(f"Repeated CV ROC-AUC:     {auc_scores.mean():.4f} +/- {auc_scores.std():.4f}")
    return f1_scores, auc_scores


def bootstrap_confidence_interval(y_true, y_pred, metric_fn, n_iterations=1000, alpha=0.05):
    """Compute non-parametric bootstrap confidence interval for a metric."""
    rng = np.random.default_rng(42)
    scores = []
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    n = len(y_true)

    for _ in range(n_iterations):
        idx = rng.integers(0, n, size=n)
        scores.append(metric_fn(y_true[idx], y_pred[idx]))

    lower = np.percentile(scores, 100 * (alpha / 2))
    upper = np.percentile(scores, 100 * (1 - alpha / 2))
    return float(np.mean(scores)), float(lower), float(upper)


def plot_diagnostics(pipeline, X_test, y_test, feature_names):
    """Generate and save Confusion Matrix, ROC Curve, and Permutation Importance plots."""
    y_pred = pipeline.predict(X_test)
    y_prob = pipeline.predict_proba(X_test)[:, 1]

    print("\n--- Hold-Out Test Classification Report ---")
    print(classification_report(y_test, y_pred))

    mean_acc, low_acc, high_acc = bootstrap_confidence_interval(y_test, y_pred, accuracy_score)
    mean_f1, low_f1, high_f1 = bootstrap_confidence_interval(
        y_test, y_pred, lambda yt, yp: f1_score(yt, yp, average="weighted")
    )
    print(f"Accuracy (95% Bootstrap CI): {mean_acc:.4f} [{low_acc:.4f}, {high_acc:.4f}]")
    print(f"F1-Score (95% Bootstrap CI): {mean_f1:.4f} [{low_f1:.4f}, {high_f1:.4f}]")
    print(f"Hold-Out ROC-AUC:            {roc_auc_score(y_test, y_prob):.4f}")

    # 1. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(confusion_matrix=cm).plot(ax=ax, cmap="Blues")
    ax.set_title("Week 5 - Confusion Matrix")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png", dpi=150)
    plt.close()

    # 2. ROC Curve
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_prob, ax=ax)
    ax.set_title("Week 5 - ROC Curve")
    plt.tight_layout()
    plt.savefig("roc_curve.png", dpi=150)
    plt.close()

    # 3. Permutation Feature Importance
    perm = permutation_importance(pipeline, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1)
    sorted_idx = perm.importances_mean.argsort()[-15:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(np.array(feature_names)[sorted_idx], perm.importances_mean[sorted_idx])
    ax.set_xlabel("Mean Decrease in Score")
    ax.set_title("Top Feature Importances (Permutation)")
    plt.tight_layout()
    plt.savefig("permutation_importance.png", dpi=150)
    plt.close()


def run_interpretability(pipeline, X_train_np, X_test_np, feature_names, class_names):
    """Run global SHAP and local LIME interpretability explanations."""
    # Global SHAP explanation (using background sample for speed)
    background = shap.sample(X_train_np, min(100, len(X_train_np)), random_state=42)
    explainer = shap.Explainer(pipeline.predict_proba, background)
    shap_values = explainer(X_test_np[:100])

    plt.figure()
    shap.summary_plot(shap_values[:, :, 1], X_test_np[:100], feature_names=feature_names, show=False)
    plt.tight_layout()
    plt.savefig("shap_summary.png", dpi=150)
    plt.close()

    # Local LIME explanation for the first test instance
    lime_explainer = LimeTabularExplainer(
        training_data=X_train_np,
        feature_names=feature_names,
        class_names=class_names,
        mode="classification",
        random_state=42,
    )
    exp = lime_explainer.explain_instance(X_test_np[0], pipeline.predict_proba, num_features=10)
    exp.save_to_file("lime_explanation.html")
    print("Saved interpretability artifacts: shap_summary.png, lime_explanation.html")


if __name__ == "__main__":
    # Load your trained Week 4 pipeline and dataset (X_train, X_test, y_train, y_test)
    # Example usage:
    # evaluate_cross_validation(best_pipeline, X_train, y_train)
    # plot_diagnostics(best_pipeline, X_test, y_test, feature_names=list(X_train.columns))
    # run_interpretability(best_pipeline, X_train.values, X_test.values, list(X_train.columns), ["Class 0", "Class 1"])
    print("Week 5 evaluation & interpretability module ready. Connect your Week 4 pipeline to run.")
