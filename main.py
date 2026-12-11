"""
Predictive Modeling for Student Performance
Algorithm: Decision Tree Classifier
Dataset: UCI Student Performance (Math course)

Target:
    pass = 1 if final grade G3 >= 10, else 0

To avoid target leakage, G1 and G2 are excluded from the predictors.
The script downloads the public UCI dataset automatically.
"""

from pathlib import Path
import io
import zipfile
import urllib.request

import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, ConfusionMatrixDisplay
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
OUTPUT.mkdir(exist_ok=True)

DATA_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"

def load_dataset():
    """Download and load the UCI Student Performance dataset."""
    print("Downloading the UCI Student Performance dataset...")

    request = urllib.request.Request(
        DATA_URL,
        headers={"User-Agent": "Mozilla/5.0"}
    )

    with urllib.request.urlopen(request, timeout=30) as response:
        archive_bytes = response.read()

    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as outer_zip:

        # Check whether another ZIP exists inside
        if "student.zip" in outer_zip.namelist():
            inner_bytes = outer_zip.read("student.zip")

            with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zip:
                with inner_zip.open("student-mat.csv") as file:
                    data = pd.read_csv(file, sep=";")

        else:
            # Dataset is directly available
            csv_name = next(
                name for name in outer_zip.namelist()
                if name.endswith("student-mat.csv")
            )

            with outer_zip.open(csv_name) as file:
                data = pd.read_csv(file, sep=";")

    return data

def main():
    data = load_dataset()

    print("\n--- DATASET OVERVIEW ---")
    print("Dataset shape:", data.shape)
    print("\nFirst five rows:")
    print(data.head())
    print("\nMissing values:", int(data.isnull().sum().sum()))

    # Create a binary target: 1 = Pass, 0 = At risk / Fail
    data["pass"] = (data["G3"] >= 10).astype(int)

    # Exclude G1 and G2 to avoid using earlier grades that are closely
    # related to the final grade. Exclude G3 because it defines the target.
    X = data.drop(columns=["G1", "G2", "G3", "pass"])
    y = data["pass"]

    # Convert categorical columns into numeric indicator columns.
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    print("\n--- TRAIN-TEST SPLIT ---")
    print(f"Training records: {len(X_train)} ({len(X_train)/len(X):.0%})")
    print(f"Testing records:  {len(X_test)} ({len(X_test)/len(X):.0%})")

    model = DecisionTreeClassifier(
        max_depth=5, min_samples_leaf=5, random_state=42, class_weight="balanced"
    )
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    print("\n--- MODEL PERFORMANCE ---")
    print(f"Accuracy : {accuracy:.3f} ({accuracy:.1%})")
    print(f"Precision: {precision:.3f}")
    print(f"Recall   : {recall:.3f}")
    print(f"F1-score : {f1:.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions, target_names=["At risk/Fail", "Pass"], zero_division=0))

    # Save metrics and report.
    metrics = pd.DataFrame({
        "Metric": ["Accuracy", "Precision", "Recall", "F1-score"],
        "Score": [accuracy, precision, recall, f1]
    })
    metrics.to_csv(OUTPUT / "model_metrics.csv", index=False)

    report_text = classification_report(
        y_test, predictions, target_names=["At risk/Fail", "Pass"], zero_division=0
    )
    (OUTPUT / "classification_report.txt").write_text(
        f"Accuracy: {accuracy:.3f}\nPrecision: {precision:.3f}\n"
        f"Recall: {recall:.3f}\nF1-score: {f1:.3f}\n\n{report_text}",
        encoding="utf-8"
    )

    # Confusion matrix.
    cm = confusion_matrix(y_test, predictions)
    display = ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["At risk/Fail", "Pass"]
    )
    display.plot(values_format="d")
    plt.title("Confusion Matrix - Student Performance")
    plt.tight_layout()
    plt.savefig(OUTPUT / "confusion_matrix.png", dpi=200)
    plt.close()

    # Feature importance.
    importance = pd.Series(
        model.feature_importances_, index=X.columns
    ).sort_values(ascending=False)
    importance.to_csv(OUTPUT / "feature_importance.csv", header=["Importance"])

    top_features = importance.head(12).sort_values()
    plt.figure(figsize=(9, 6))
    top_features.plot(kind="barh")
    plt.xlabel("Feature importance")
    plt.title("Top Factors Used by the Decision Tree")
    plt.tight_layout()
    plt.savefig(OUTPUT / "feature_importance.png", dpi=200)
    plt.close()

    # A readable tree diagram.
    plt.figure(figsize=(18, 10))
    plot_tree(
        model, feature_names=list(X.columns),
        class_names=["At risk/Fail", "Pass"],
        filled=True, rounded=True, fontsize=7
    )
    plt.title("Decision Tree for Student Performance Prediction")
    plt.tight_layout()
    plt.savefig(OUTPUT / "decision_tree.png", dpi=200)
    plt.close()

    print("\n--- TOP FIVE IMPORTANT FEATURES ---")
    print(importance.head(5).to_string())

    # Automatically create a cautious interpretation.
    top_name = importance.index[0] if len(importance) else "No feature"
    interpretation = (
        "The model predicts whether a student passes (final grade G3 >= 10) "
        "using demographic, family, school, study-habit and attendance-related "
        "features. The most influential feature in this fitted tree is "
        f"'{top_name}'. Feature importance indicates how much a feature helped "
        "the tree make its splits; it does not prove that the feature causes "
        "better or worse performance. Results depend on this dataset and split."
    )
    (OUTPUT / "interpretation.txt").write_text(interpretation, encoding="utf-8")

    print("\n--- INTERPRETATION ---")
    print(interpretation)
    print(f"\nDone! Check the '{OUTPUT.name}' folder for graphs and result files.")

if __name__ == "__main__":
    main()
