import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import cohen_kappa_score


def apply_thresholds(scores: np.ndarray, thresholds: list[float]) -> np.ndarray:
    """
    Applies thresholds to scores. At edges, the function assigns the next higher integer value. 
    For example, if thresholds are [0.5, 1.5, 2.5, 3.5] and scores are [0.5, 1.5, 2.5], then
    the output will be [1, 2, 3].

    Args:
        scores (np.ndarray): Scores to apply thresholds to.
        thresholds (list[float]): Thresholds to apply to scores.

    Returns:
        np.ndarray
    """
    return np.digitize(scores, thresholds)



class ThresholdOptimizer:
    """
    A class to optimize thresholds for a multi-class classification problem using the Cohen's Kappa score.
    
    Args:
        initial_thresholds (list[float], optional): Initial thresholds to start the optimization. 
            Defaults to [0.5, 1.5, 2.5, 3.5].
    
    Attributes:
        initial_thresholds (list[float]): Initial thresholds to start the optimization.
        best_thresholds (list[float]): Starts as a copy of initial_thresholds. 
            Optimized thresholds after fitting.
    """
    def __init__(self, initial_thresholds: list[float] | None = None):
        self.initial_thresholds = initial_thresholds if initial_thresholds is not None else [0.5, 1.5, 2.5, 3.5]
        self.best_thresholds = self.initial_thresholds.copy()

    def _loss_func(self, thresholds: list[float], raw_preds: np.ndarray, targets: np.ndarray) -> float:
        thresholds = sorted(thresholds)
        preds = apply_thresholds(raw_preds, thresholds)
        score = cohen_kappa_score(targets, preds, weights='quadratic')
        return -score

    def fit(self, raw_preds: np.ndarray, targets: np.ndarray):
        res = minimize(
            self._loss_func,
            self.initial_thresholds,
            args=(raw_preds, targets),
            method='Nelder-Mead',
        )
        self.best_thresholds = sorted(res.x)
        return self.best_thresholds

    def predict(self, raw_preds: np.ndarray):
        return apply_thresholds(raw_preds, self.best_thresholds)