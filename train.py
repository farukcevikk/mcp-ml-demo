"""Train and evaluate a small Iris classifier, then save local artifacts."""

import json
from pathlib import Path

import joblib
import sklearn
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE_DIR = Path(__file__).resolve().parent


def main() -> None:
    iris = load_iris()
    x_train, x_test, y_train, y_test = train_test_split(
        iris.data, iris.target, test_size=0.2, stratify=iris.target, random_state=42
    )
    # Fit scaling only on the training set to avoid test-data leakage.
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=200))
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)

    metrics = {
        "dataset": "Iris",
        "model": "StandardScaler + LogisticRegression",
        "features": ["sepal_length", "sepal_width", "petal_length", "petal_width"],
        "feature_unit": "cm",
        "classes": iris.target_names.tolist(),
        "accuracy": float(accuracy_score(y_test, predictions)),
        "f1_macro": float(f1_score(y_test, predictions, average="macro")),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "train_samples": len(y_train),
        "test_samples": len(y_test),
        "random_state": 42,
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(model, BASE_DIR / "model.joblib")
    (BASE_DIR / "metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Trained: {metrics['model']}")
    print(f"Split: {len(y_train)} train / {len(y_test)} test (stratified, seed=42)")
    print(f"Test accuracy: {metrics['accuracy']:.2%}")
    print(f"Macro F1: {metrics['f1_macro']:.4f}")
    print("Saved: model.joblib and metrics.json")


if __name__ == "__main__":
    main()
