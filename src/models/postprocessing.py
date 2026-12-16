import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax
from sklearn.metrics import cohen_kappa_score


def logits_to_probs_and_preds(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert raw class logits of shape (N, C) into probabilities and argmax class indices.

    Args:
        logits (np.ndarray): Array of raw class scores (logits) of shape `(N, C)`, 
            where `N` is the number of samples and `C` is the number of classes.
    
    Returns:
        tuple[np.ndarray, np.ndarray]: A tuple `(probs, preds)` containing:
            - `probs`: Array of class probabilities of shape `(N, C)`.
            - `preds`: Array of predicted class indices of shape `(N,)`.
    """
    probs = softmax(logits, axis=1)
    preds = np.argmax(logits, axis=1)
    return probs, preds


def apply_thresholds(scores: np.ndarray, thresholds: list[float]) -> np.ndarray:
    """
    Apply thresholds to scores. At edges, the function assigns the next higher integer value. 
    For example, if thresholds are [0.5, 1.5, 2.5, 3.5] and scores are [0.5, 1.5, 2.5], then
    the output will be [1, 2, 3].

    Args:
        scores (np.ndarray): Scores to apply thresholds to.
        thresholds (list[float]): Thresholds to apply to scores.

    Returns:
        np.ndarray: Integer array of bin indices with the same shape 
            as `scores` and values in `0..len(thresholds)`.
    """
    return np.digitize(scores, thresholds)


def ensemble_score(probs_clf: np.ndarray, raw_pred_reg: np.ndarray | float, w: float) -> np.ndarray | float:
    """
    Blend classification expected value and regression output into one score.

    Supports both batched inputs (multiple samples) and single-sample inputs.

    Args:
        probs_clf (np.ndarray): Post-softmax classification probabilities 
            summing to 1 along the last axis. Class indices are assumed to 
            correspond directly to ordinal retinopathy severity grades (`0` to `C - 1`). 
            Expected shape is `(N, C)` for a batch of `N` samples or `(C,)`
            for a single sample, where `C` is the number of classes.
        raw_pred_reg (np.ndarray | float): Raw regression prediction(s).
            Expected shape is `(N,)` for a batch or a scalar (`float` / 0D array) 
            for a single sample.
        w (float): Weight for the classification score in the ensemble (typically in [0, 1]).

    Returns:
        np.ndarray | float: Continuous (pre-thresholding) ensemble score(s). 
            Returns a 1D array of shape `(N,)` if batched inputs are provided, 
            or a scalar (`np.floating`) for a single sample.
    
    Raises:
        ValueError: If `raw_pred_reg` shape does not match the batch size of `probs_clf`
            (e.g., has shape `(N, 1)` instead of `(N,)`).
    """
    if np.shape(raw_pred_reg) != probs_clf.shape[:-1]:
        raise ValueError(
            f"Expected `raw_pred_reg` shape {probs_clf.shape[:-1]}, "
            f"got {np.shape(raw_pred_reg)}."
        )
    
    class_values = np.arange(probs_clf.shape[-1])
    class_score = np.sum(probs_clf * class_values, axis=-1)
    return w * class_score + (1 - w) * raw_pred_reg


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