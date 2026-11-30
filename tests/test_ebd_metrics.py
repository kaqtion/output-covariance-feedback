import numpy as np
import pytest

from ebd_credit.classification import binary_auc, classification_metrics


def test_auc_ties_match_independent_pairwise_definition():
    scores = np.array([.2, .2, .8, -.1, .8, .9])
    positive = np.array([True, False, True, True, False, False])
    expected = np.mean([float(a > b) + .5 * float(a == b) for a in scores[positive] for b in scores[~positive]])
    assert binary_auc(scores, positive) == pytest.approx(expected)
    assert binary_auc(np.zeros(6), positive) == .5
    assert binary_auc(scores, np.ones(6)) is None


def test_metrics_from_full_confusion_matrix_and_missing_classes():
    logits = np.array([[.9, 0, 0], [.7, .8, 0], [.6, 0, 0], [0, 0, 1.]])
    result = classification_metrics(logits, np.array([0, 0, 1, 2]))
    assert result["accuracy"] == .5
    assert result["confusion_matrix"] == [[1, 1, 0], [1, 0, 0], [0, 0, 1]]
    assert result["macro_precision"] == .5 and result["macro_recall"] == .5 and result["macro_f1"] == .5
    assert result["auc_defined_class_count"] == 3
    missing = classification_metrics(logits[:3], np.array([0, 0, 1]))
    assert missing["macro_auc"] is None and missing["auc_defined_class_count"] == 2
    assert missing["macro_auc_defined_classes"] is not None
    with pytest.raises(ValueError):
        classification_metrics(np.array([[np.nan, 1]]), np.array([0]))
