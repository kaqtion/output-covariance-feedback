"""Whole-partition classification metrics; raw linear outputs are OvR AUC scores."""

import numpy as np


def binary_auc(scores, positive):
    scores, positive = np.asarray(scores), np.asarray(positive, dtype=bool)
    n_positive = int(positive.sum())
    n_negative = len(positive) - n_positive
    if n_positive == 0 or n_negative == 0:
        return None
    order = np.argsort(scores, kind="stable")
    ordered = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
    ends = np.r_[starts[1:], len(scores)]
    for start, end in zip(starts, ends):
        ranks[order[start:end]] = (start + 1 + end) / 2
    return float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2) / (n_positive * n_negative))


def classification_metrics(logits, labels):
    logits, labels = np.asarray(logits, dtype=np.float64), np.asarray(labels)
    if logits.ndim != 2 or len(logits) == 0 or labels.shape != (len(logits),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Expected nonempty [examples, classes] scores and integer labels")
    if not np.isfinite(logits).all() or np.any(labels < 0) or np.any(labels >= logits.shape[1]):
        raise ValueError("Non-finite scores or invalid labels")
    classes = logits.shape[1]
    predictions = logits.argmax(1)
    confusion = np.bincount(labels * classes + predictions, minlength=classes * classes).reshape(classes, classes)
    true_positive = confusion.diagonal()
    precision = np.divide(true_positive, confusion.sum(0), out=np.zeros(classes, dtype=float), where=confusion.sum(0) != 0)
    recall = np.divide(true_positive, confusion.sum(1), out=np.zeros(classes, dtype=float), where=confusion.sum(1) != 0)
    f1 = np.divide(2 * precision * recall, precision + recall, out=np.zeros(classes, dtype=float), where=(precision + recall) != 0)
    aucs = [binary_auc(logits[:, k], labels == k) for k in range(classes)]
    defined = [v for v in aucs if v is not None]
    targets = np.eye(classes)[labels]
    return dict(examples=len(labels), accuracy=float(np.mean(predictions == labels)),
                mse=float(np.mean((logits - targets) ** 2)), macro_precision=float(precision.mean()),
                macro_recall=float(recall.mean()), macro_f1=float(f1.mean()),
                macro_auc=None if len(defined) != classes else float(np.mean(defined)),
                macro_auc_defined_classes=None if not defined else float(np.mean(defined)),
                auc_defined_class_count=len(defined), per_class_auc=aucs, confusion_matrix=confusion.tolist(),
                zero_division_policy="zero for precision/recall/F1; macro includes all output classes",
                auc_policy="raw linear output per class; tied ranks averaged; full macro undefined if any class lacks positives/negatives")
