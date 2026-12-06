import os
import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from preprocess import load_and_preprocess_data


def find_best_tree_depth(X_train, y_train):
    """Tunes Decision Tree max_depth using 5-fold cross-validation F1-score."""
    depths = [3, 5, 7, 9, 12, 15]
    depth_results = []

    for d in depths:
        clf = DecisionTreeClassifier(max_depth=d, class_weight="balanced", random_state=42)
        cv_f1 = cross_val_score(clf, X_train, y_train, cv=5, scoring="f1").mean()
        train_f1 = f1_score(y_train, clf.fit(X_train, y_train).predict(X_train))
        depth_results.append({"max_depth": d, "train_f1": round(train_f1, 4), "cv_f1": round(cv_f1, 4)})

    depth_df = pd.DataFrame(depth_results)
    best_depth = int(depth_df.loc[depth_df["cv_f1"].idxmax(), "max_depth"])
    print("\nDecision Tree Depth Tuning (Overfitting Check):")
    print(depth_df.to_string(index=False))
    print(f"Selected best max_depth = {best_depth}")
    return best_depth, depth_df


def train_and_compare():
    os.makedirs("outputs", exist_ok=True)
    X_train, X_test, y_train, y_test, feature_names, scaler = load_and_preprocess_data()

    # Tune Decision Tree depth to avoid overfitting
    best_depth, depth_df = find_best_tree_depth(X_train, y_train)
    depth_df.to_csv("outputs/tree_depth_tuning.csv", index=False)

    models = {
        "Logistic Regression (Baseline)": LogisticRegression(
            class_weight="balanced", max_iter=1000, random_state=42
        ),
        f"Decision Tree (depth={best_depth})": DecisionTreeClassifier(
            max_depth=best_depth, class_weight="balanced", random_state=42
        ),
        "Random Forest (Ensemble)": RandomForestClassifier(
            n_estimators=100, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
        ),
    }

    results = []
    trained_models = {}

    print("\nTraining and evaluating models on test set...")
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_test, y_pred), 4),
            "Precision": round(precision_score(y_test, y_pred), 4),
            "Recall": round(recall_score(y_test, y_pred), 4),
            "F1-Score": round(f1_score(y_test, y_pred), 4),
            "ROC-AUC": round(roc_auc_score(y_test, y_prob), 4),
        })
        trained_models[name] = model

    results_df = pd.DataFrame(results)
    print("\n=== Model Comparison Results (Test Set) ===")
    print(results_df.to_string(index=False))

    # Save comparison table and trained artifacts locally for evaluation & demo
    results_df.to_csv("outputs/model_comparison.csv", index=False)
    joblib.dump(
        {
            "models": trained_models,
            "scaler": scaler,
            "feature_names": feature_names,
            "X_test": X_test,
            "y_test": y_test,
        },
        "outputs/trained_artifacts.pkl",
    )
    print("\nSaved comparison table to 'outputs/model_comparison.csv'")


if __name__ == "__main__":
    train_and_compare()