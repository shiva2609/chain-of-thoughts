"""Statistical analysis helpers for RQ1-RQ3 (Kendall tau, Cohen kappa, bootstrap CIs, McNemar)."""

from typing import Sequence
import numpy as np
from scipy.stats import binomtest, kendalltau
from sklearn.metrics import cohen_kappa_score


def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 1000,
    ci: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, lower_ci, upper_ci) over item-level binary/numeric scores."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    means = np.empty(n_resamples, dtype=float)
    n = len(arr)
    for i in range(n_resamples):
        sample = arr[rng.integers(0, n, size=n)]
        means[i] = np.mean(sample)
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(means, [alpha, 1.0 - alpha])
    return float(np.mean(arr)), float(lo), float(hi)


def mcnemar_test(cond_a: Sequence[bool], cond_b: Sequence[bool]) -> dict[str, float]:
    """Exact paired McNemar test on two binary flip/correctness vectors."""
    a = np.asarray(cond_a, dtype=bool)
    b = np.asarray(cond_b, dtype=bool)
    n01 = int(np.sum((~a) & b))
    n10 = int(np.sum(a & (~b)))
    n = n01 + n10
    if n == 0:
        return {"n01": 0, "n10": 0, "p_value": 1.0}
    res = binomtest(min(n01, n10), n=n, p=0.5, alternative="two-sided")
    return {"n01": n01, "n10": n10, "p_value": float(res.pvalue)}


def cell_rank_agreement(scores_a: Sequence[float], scores_b: Sequence[float]) -> dict[str, float]:
    """Kendall's tau rank correlation between two tests across (model x task) cells."""
    if len(scores_a) < 2:
        return {"tau": 0.0, "p_value": 1.0}
    tau, p = kendalltau(scores_a, scores_b)
    return {"tau": round(float(tau), 4), "p_value": round(float(p), 4)}


def item_reliance_kappa(labels_a: Sequence[int], labels_b: Sequence[int]) -> float:
    """Pairwise Cohen's kappa on binary item-level CoT-reliance labels."""
    if not labels_a:
        return 0.0
    return round(float(cohen_kappa_score(labels_a, labels_b)), 4)
