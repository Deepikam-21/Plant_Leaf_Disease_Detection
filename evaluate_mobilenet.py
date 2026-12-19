"""Evaluate the separate MobileNetV2 model on the held-out test split."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support,
    classification_report, confusion_matrix
)
from config import TEST, RESULTS, EXTS, SEED, IMG_SIZE, BATCH
from train_mobilenet import list_files, make_dataset, MOBILENET_PATH, MOBILENET_CLASSES

def main():
    if not MOBILENET_PATH.exists() or not MOBILENET_CLASSES.exists():
        raise SystemExit("MobileNetV2 files not found. Run train_mobilenet.py first.")

    model = tf.keras.models.load_model(MOBILENET_PATH)
    names = json.loads(MOBILENET_CLASSES.read_text())
    if model.output_shape[-1] != len(names):
        raise SystemExit("MobileNetV2 output classes do not match class_names_mobilenet.json.")

    files, actual = list_files(TEST, names)
    if not files:
        raise SystemExit("No test images found. Check dataset/test.")

    dataset = make_dataset(files, actual, shuffle=False)
    predicted = model.predict(dataset, verbose=1).argmax(axis=1)
    ids = list(range(len(names)))

    precision, recall, f1, _ = precision_recall_fscore_support(
        actual, predicted, labels=ids, average="macro", zero_division=0
    )
    metrics = {
        "accuracy": float(accuracy_score(actual, predicted)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "test_images": len(actual),
        "architecture": "MobileNetV2"
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "mobilenet_metrics.json").write_text(
        json.dumps(metrics, indent=2)
    )
    (RESULTS / "mobilenet_classification_report.txt").write_text(
        classification_report(
            actual, predicted, labels=ids,
            target_names=names, zero_division=0
        )
    )

    plt.figure(figsize=(18, 16))
    sns.heatmap(
        confusion_matrix(actual, predicted, labels=ids),
        cmap="Greens", xticklabels=names, yticklabels=names
    )
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("MobileNetV2 Confusion Matrix")
    plt.tight_layout()
    plt.savefig(RESULTS / "mobilenet_confusion_matrix.png", dpi=130)
    plt.close()
    print(metrics)

if __name__ == "__main__":
    main()
