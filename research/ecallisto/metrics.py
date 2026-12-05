"""Report overall and per-class solar-burst classification performance."""

from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from .records import CLASSES


def classification_metrics(actual, predicted) -> dict:
    labels = range(len(CLASSES))
    precision, recall, f1, count = precision_recall_fscore_support(
        actual, predicted, labels=labels, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1_score(actual, predicted, labels=labels, average="macro", zero_division=0)),
        "confusion_matrix": confusion_matrix(actual, predicted, labels=labels).tolist(),
        "classes": {
            name: {"precision": float(precision[i]), "recall": float(recall[i]),
                   "f1": float(f1[i]), "count": int(count[i])}
            for i, name in enumerate(CLASSES)
        },
    }
