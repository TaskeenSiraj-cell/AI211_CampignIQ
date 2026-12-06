import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
)


def generate_evaluation_plots():
    artifacts_path = "outputs/trained_artifacts.pkl"
    if not os.path.exists(artifacts_path):
        raise FileNotFoundError("Run 'python src/train_models.py' first to generate trained artifacts.")

    data = joblib.load(artifacts_path)
    models = data["models"]
    feature_names = data["feature_names"]
    X_test = data["X_test"]
    y_test = data["y_test"]

    # 1. Print detailed classification reports & plot side-by-side Confusion Matrices
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (name, model) in zip(axes, models.items()):
        y_pred = model.predict(X_test)
        print(f"\n--- Classification Report: {name} ---")
        print(classification_report(y_test, y_pred, target_names=["No (0)", "Yes (1)"]))

        cm = confusion_matrix(y_test, y_pred)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Pred: No", "Pred: Yes"],
            yticklabels=["Actual: No", "Actual: Yes"],
        )
        ax.set_title(name, fontsize=10, fontweight="bold")

    plt.tight_layout()
    plt.savefig("outputs/confusion_matrices.png", dpi=300)
    plt.close()

    # 2. Grouped Bar Chart comparing Precision, Recall, F1-Score, and ROC-AUC
    comp_df = pd.read_csv("outputs/model_comparison.csv")
    metrics_to_plot = ["Precision", "Recall", "F1-Score", "ROC-AUC"]
    melted_df = comp_df.melt(id_vars="Model", value_vars=metrics_to_plot, var_name="Metric", value_name="Score")

    plt.figure(figsize=(10, 5))
    sns.barplot(data=melted_df, x="Metric", y="Score", hue="Model", palette="viridis")
    plt.ylim(0, 1.05)
    plt.title("Model Performance Comparison on Imbalanced Test Set", fontsize=12, fontweight="bold")
    plt.ylabel("Score")
    plt.legend(title="Classifier", loc="lower right")
    plt.tight_layout()
    plt.savefig("outputs/model_comparison_chart.png", dpi=300)
    plt.close()

    # 3. ROC Curves for all three classifiers
    plt.figure(figsize=(7.5, 5.5))
    for name, model in models.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        auc_score = roc_auc_score(y_test, y_prob)
        plt.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_score:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Guess (AUC = 0.500)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate (Recall)")
    plt.title("ROC Curves Comparison", fontsize=12, fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig("outputs/roc_curves.png", dpi=300)
    plt.close()

    # 4. Decision Tree Overfitting Curve (Train F1 vs. 5-Fold CV F1)
    tuning_path = "outputs/tree_depth_tuning.csv"
    if os.path.exists(tuning_path):
        depth_df = pd.read_csv(tuning_path)
        plt.figure(figsize=(7.5, 4.8))
        plt.plot(depth_df["max_depth"], depth_df["train_f1"], marker="o", linewidth=2, label="Training F1-Score")
        plt.plot(depth_df["max_depth"], depth_df["cv_f1"], marker="s", linewidth=2, label="5-Fold CV F1-Score")
        plt.xlabel("Decision Tree max_depth")
        plt.ylabel("F1-Score")
        plt.title("Bias-Variance Tradeoff: Decision Tree Depth Tuning", fontsize=12, fontweight="bold")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig("outputs/tree_depth_overfitting.png", dpi=300)
        plt.close()

    # 5. Top 12 Most Important Features (from Random Forest)
    rf_model = models["Random Forest (Ensemble)"]
    importances = rf_model.feature_importances_
    top_indices = np.argsort(importances)[-12:]
    top_features = [feature_names[i] for i in top_indices]
    top_scores = importances[top_indices]

    plt.figure(figsize=(9, 5.5))
    plt.barh(top_features, top_scores, color="#2b5c8f")
    plt.xlabel("Feature Importance (Gini Importance)")
    plt.title("Top 12 Customer & Campaign Drivers (Random Forest)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig("outputs/feature_importance.png", dpi=300)
    plt.close()

    print("\nAll 5 evaluation plots successfully saved inside 'outputs/' folder!")


if __name__ == "__main__":
    generate_evaluation_plots()