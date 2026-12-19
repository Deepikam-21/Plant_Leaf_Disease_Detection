import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix
from config import TEST, RESULTS
from train_model import list_files, make_ds
from utils.prediction import load_model_and_classes

def main():
    model, names = load_model_and_classes()
    files, y = list_files(TEST, names)
    if not files:
        raise SystemExit("No test images. Run prepare_dataset.py first.")
    pred = model.predict(make_ds(files, y)).argmax(1)
    ids = list(range(len(names)))
    p, r, f, _ = precision_recall_fscore_support(y, pred, labels=ids, average="macro", zero_division=0)
    metrics = dict(accuracy=accuracy_score(y, pred), precision=p, recall=r, f1=f, test_images=len(y))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "metrics.json").write_text(json.dumps(metrics, indent=2))
    (RESULTS / "classification_report.txt").write_text(
        classification_report(y, pred, labels=ids, target_names=names, zero_division=0))
    plt.figure(figsize=(18, 16))
    sns.heatmap(confusion_matrix(y, pred, labels=ids), cmap="Greens", xticklabels=names, yticklabels=names)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(RESULTS / "confusion_matrix.png", dpi=130)
    print(metrics)

if __name__ == "__main__":
    main()
