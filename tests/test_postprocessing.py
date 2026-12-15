import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

from src.models.postprocessing import (
    ThresholdOptimizer,
    apply_thresholds,
    ensemble_score,
)


def test_apply_thresholds_edge_cases():
    """Verifies that the apply_thresholds function correctly applies thresholds to scores."""
    scores = np.array([0, 0.5, 1.5, 2.5, 3.5, 4])
    thresholds = [0.5, 1.5, 2.5, 3.5]
    expected_output = np.array([0, 1, 2, 3, 4, 4])

    output = apply_thresholds(scores, thresholds)
    assert np.array_equal(output, expected_output)


def test_threshold_lists_are_independent():
    """
    Verifies that the initial_thresholds and best_thresholds 
    are independent from each other and across instances.
    """
    opt1 = ThresholdOptimizer()
    opt2 = ThresholdOptimizer()

    opt1.initial_thresholds[0] = 0.3
    assert opt1.best_thresholds == [0.5, 1.5, 2.5, 3.5]
    assert opt2.initial_thresholds == [0.5, 1.5, 2.5, 3.5]


def test_threshold_optimizer_fit():
    """
    Verifies that the ThresholdOptimizer class correctly optimizes thresholds.
    """
    rng = np.random.default_rng(42)
    targets = np.repeat(np.arange(5), 10) # 50 examples, 10 for each class 0..4
    shift = 0.4
    # Centers of classes are shifted by shift + small noise
    raw_preds = targets + shift + rng.normal(loc=0.0, scale=0.2, size=len(targets))
    
    optimizer = ThresholdOptimizer()
    predicted_default = optimizer.predict(raw_preds)
    qwk_default = cohen_kappa_score(targets, predicted_default, weights="quadratic")

    best_thresholds = optimizer.fit(raw_preds, targets)
    predicted_optimized = optimizer.predict(raw_preds)
    qwk_optimized = cohen_kappa_score(targets, predicted_optimized, weights="quadratic")

    assert qwk_optimized > qwk_default
    assert np.all(np.diff(best_thresholds) >= 0)
    assert np.mean(best_thresholds) > np.mean(optimizer.initial_thresholds)


def test_ensemble_score_batch():
    """
    Verifies that the ensemble_score function correctly computes scores for a batch.
    """
    probs_clf = np.array([[0.1, 0.2, 0.3, 0.4],
                          [0.3, 0.3, 0.2, 0.2],
                          [0.25, 0.25, 0.25, 0.25]])
    raw_pred_reg = np.array([1.5, 2.0, 2.5])
    w = 0.6
    # Expected ensemble_score is computed as follows:
    # 1st example: class_score = 0.1*0 + 0.2*1 + 0.3*2 + 0.4*3 = 2.0
    #              ensemble    = 0.6*2.0 + 0.4*1.5 = 1.2 + 0.6 = 1.8
    # 2nd example: class_score = 0.3*0 + 0.3*1 + 0.2*2 + 0.2*3 = 1.3
    #              ensemble    = 0.6*1.3 + 0.4*2.0 = 0.78 + 0.8 = 1.58
    # 3rd example: class_score = 0.25*0 + 0.25*1 + 0.25*2 + 0.25*3 = 1.5
    #              ensemble    = 0.6*1.5 + 0.4*2.5 = 0.9 + 1.0 = 1.9
    expected_output = np.array([1.8, 1.58, 1.9])
    result = ensemble_score(probs_clf, raw_pred_reg, w)
    np.testing.assert_allclose(result, expected_output)


def test_ensemble_score_single_example():
    """
    Verifies that the ensemble_score function correctly computes scores for a single example.
    """
    probs_clf = np.array([0.1, 0.2, 0.3, 0.4])
    raw_pred_reg = 1.5
    w = 0.6
    # Expected ensemble_score is computed as follows:
    # class_score = 0.1*0 + 0.2*1 + 0.3*2 + 0.4*3 = 2.0
    # ensemble    = 0.6*2.0 + 0.4*1.5 = 1.2 + 0.6 = 1.8
    expected_output = 1.8
    result = ensemble_score(probs_clf, raw_pred_reg, w)    
    assert np.ndim(result) == 0 
    np.testing.assert_allclose(result, expected_output)


def test_ensemble_score_invalid_reg_shape():
    """
    Verifies that ensemble_score function raises ValueError when raw_pred_reg has shape (N, 1).
    """
    probs_clf = np.array([[0.1, 0.2, 0.3, 0.4],
                          [0.3, 0.3, 0.2, 0.2],
                          [0.25, 0.25, 0.25, 0.25]])  # (3, 4)
    raw_pred_reg = np.array([[1.5], [2.0], [2.5]])    # invalid shape (3, 1)

    with pytest.raises(ValueError, match="Expected `raw_pred_reg` shape"):
        ensemble_score(probs_clf, raw_pred_reg, w=0.6)