import pytest
import torch
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    roc_auc_score,
)

from pygda.metrics import (
    eval_average_precision,
    eval_macro_f1,
    eval_micro_f1,
    eval_precision_at_k,
    eval_recall_at_k,
    eval_roc_auc,
)


LABEL = torch.tensor([1, 0, 1, 1, 0])
SCORE = torch.tensor([0.9, 0.8, 0.7, 0.6, 0.5])


def test_at_k_returns_python_float():
    recall = eval_recall_at_k(LABEL, SCORE, k=3)
    precision = eval_precision_at_k(LABEL, SCORE, k=3)

    assert isinstance(recall, float)
    assert isinstance(precision, float)


def test_at_k_hand_computed_values():
    # Top-3 scores select labels [1, 0, 1] -> 2 hits out of 3 positives.
    assert eval_recall_at_k(LABEL, SCORE, k=3) == pytest.approx(2 / 3)
    assert eval_precision_at_k(LABEL, SCORE, k=3) == pytest.approx(2 / 3)


def test_at_k_respects_score_ordering():
    label = torch.tensor([1, 0, 1, 0])
    score = torch.tensor([0.1, 0.9, 0.8, 0.2])
    # Top-2 scores select labels [0, 1] -> 1 hit out of 2 positives.
    assert eval_recall_at_k(label, score, k=2) == pytest.approx(0.5)
    assert eval_precision_at_k(label, score, k=2) == pytest.approx(0.5)


def test_at_k_default_k_is_number_of_positives():
    assert eval_recall_at_k(LABEL, SCORE) == pytest.approx(
        eval_recall_at_k(LABEL, SCORE, k=3))
    assert eval_precision_at_k(LABEL, SCORE) == pytest.approx(
        eval_precision_at_k(LABEL, SCORE, k=3))


@pytest.mark.parametrize("metric", [eval_recall_at_k, eval_precision_at_k])
def test_at_k_rejects_invalid_k(metric):
    with pytest.raises(ValueError):
        metric(LABEL, SCORE, k=0)
    with pytest.raises(ValueError):
        metric(LABEL, SCORE, k=-1)
    with pytest.raises(ValueError):
        metric(LABEL, SCORE, k=len(SCORE) + 1)
    with pytest.raises(ValueError):
        metric(LABEL, SCORE, k=1.5)


@pytest.mark.parametrize("metric", [eval_recall_at_k, eval_precision_at_k])
def test_at_k_rejects_empty_inputs(metric):
    with pytest.raises(ValueError):
        metric(torch.tensor([], dtype=torch.long), torch.tensor([]))


@pytest.mark.parametrize("metric", [eval_recall_at_k, eval_precision_at_k])
def test_at_k_rejects_mismatched_lengths(metric):
    with pytest.raises(ValueError):
        metric(LABEL, SCORE[:3])


@pytest.mark.parametrize("metric", [eval_recall_at_k, eval_precision_at_k])
def test_at_k_rejects_labels_without_positives(metric):
    # With the default k, no positive labels yield k=0, which previously
    # produced a NaN tensor instead of an error.
    with pytest.raises(ValueError):
        metric(torch.zeros(3, dtype=torch.long), SCORE[:3])


def test_recall_at_k_rejects_labels_without_positives_for_explicit_k():
    # Recall is undefined without positives even for a valid k.
    with pytest.raises(ValueError):
        eval_recall_at_k(torch.zeros(3, dtype=torch.long), SCORE[:3], k=2)


def test_precision_at_k_defined_without_positives_for_explicit_k():
    precision = eval_precision_at_k(
        torch.zeros(3, dtype=torch.long), SCORE[:3], k=2)
    assert isinstance(precision, float)
    assert precision == 0.0


def test_roc_auc_matches_sklearn():
    label = torch.tensor([0, 1, 1, 0, 1])
    score = torch.tensor([0.1, 0.8, 0.4, 0.6, 0.9])

    result = eval_roc_auc(label, score)

    assert isinstance(result, float)
    expected = roc_auc_score(label.numpy(), score.numpy())
    if expected < 0.5:
        expected = 1 - expected
    assert result == pytest.approx(expected)


def test_average_precision_matches_sklearn():
    label = torch.tensor([0, 1, 1, 0, 1])
    score = torch.tensor([0.1, 0.8, 0.4, 0.6, 0.9])

    result = eval_average_precision(label, score)

    assert isinstance(result, float)
    assert result == pytest.approx(
        average_precision_score(label.numpy(), score.numpy()))


def test_micro_and_macro_f1_match_sklearn():
    label = torch.tensor([0, 1, 2, 2, 1, 0])
    pred = torch.tensor([0, 2, 2, 1, 1, 0])

    micro = eval_micro_f1(label, pred)
    macro = eval_macro_f1(label, pred)

    assert isinstance(micro, float)
    assert isinstance(macro, float)
    assert micro == pytest.approx(
        f1_score(label.numpy(), pred.numpy(), average='micro'))
    assert macro == pytest.approx(
        f1_score(label.numpy(), pred.numpy(), average='macro'))
