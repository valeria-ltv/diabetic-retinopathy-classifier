import numpy as np
from sklearn.metrics import cohen_kappa_score

from src.models.postprocessing import ThresholdOptimizer, apply_thresholds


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
