"""Conformal C2ST: turning weak classifiers into strong two-sample tests.

Official implementation of

    Vansh Bansal*, Tianyu Chen*, James G. Scott (*equal contribution).
    Conformal C2ST: Turning weak classifiers into strong two-sample tests.
    ICML 2026 (PMLR 306). arXiv:2507.17026.

We observe samples from two distributions P and Q and test H0: P = Q.
Given a score function s(x) that is larger for samples that look like P
(typically a classifier trained on separate data), each sample from Q is
turned into a conformal p-value by ranking its score among the scores of
calibration samples from P. Under H0 these p-values are Uniform(0, 1);
under the alternative they concentrate near 0. Only the ranking of the
scores matters, so the tests are valid for any classifier and keep their
power even when the classifier is weak or poorly calibrated.
"""

from typing import NamedTuple

import numpy as np
from scipy import stats

__all__ = ["conformal_uniform_test", "conformal_multiple_test", "ConformalTestResult"]


class ConformalTestResult(NamedTuple):
    statistic: float
    pvalue: float


def conformal_uniform_test(cal_scores, test_scores, rng=None):
    """Conformal C2ST, uniform variant (exact finite-sample validity).

    Each sample from Q gets its own calibration set of m samples from P, so
    the n_q conformal p-values are i.i.d. Uniform(0, 1) under H0. Their
    uniformity is checked with a Kolmogorov-Smirnov test.

    Args:
        cal_scores: scores of samples from P, shape (n_q, m), where row j is
            the calibration set of test point j. A flat array of length
            n_q * m is reshaped to (n_q, m).
        test_scores: scores of samples from Q, shape (n_q,).
        rng: seed or numpy Generator for the random tie-breaking.

    Returns:
        ConformalTestResult with the KS statistic and the p-value.
    """
    test = np.asarray(test_scores, dtype=float).ravel()
    cal = np.asarray(cal_scores, dtype=float)
    n_q = test.size
    if cal.ndim == 1:
        if cal.size % n_q != 0:
            raise ValueError(f"len(cal_scores)={cal.size} is not a multiple of len(test_scores)={n_q}")
        cal = cal.reshape(n_q, -1)
    if cal.ndim != 2 or cal.shape[0] != n_q:
        raise ValueError(f"cal_scores must have shape (n_q, m) with n_q={n_q}, got {cal.shape}")
    m = cal.shape[1]
    rng = np.random.default_rng(rng)

    # Eq. (1): rank of the test score among the m + 1 scores, ties broken at random
    less = (cal < test[:, None]).sum(axis=1)
    ties = (cal == test[:, None]).sum(axis=1)
    u = (less + rng.uniform(size=n_q) * (1 + ties)) / (m + 1)

    ks = stats.kstest(u, "uniform")
    return ConformalTestResult(float(ks.statistic), float(ks.pvalue))


def conformal_multiple_test(cal_scores, test_scores, rng=None):
    """Conformal C2ST, multiple variant (same sample budget as a standard C2ST).

    All samples from Q share one calibration set from P, so the test uses
    n_p + n_q samples. The mean conformal p-value is a Mann-Whitney-type
    U-statistic; the test rejects when it is significantly below 1/2, using
    a normal approximation (asymptotically valid).

    Args:
        cal_scores: scores of samples from P, shape (n_p,).
        test_scores: scores of samples from Q, shape (n_q,).
        rng: seed or numpy Generator for the random tie-breaking.

    Returns:
        ConformalTestResult with the z statistic and the one-sided p-value.
    """
    cal = np.asarray(cal_scores, dtype=float).ravel()
    test = np.asarray(test_scores, dtype=float).ravel()
    n_p, n_q = cal.size, test.size
    rng = np.random.default_rng(rng)

    # conformal p-value of each test point against the shared calibration set
    cal_sorted = np.sort(cal)
    less = np.searchsorted(cal_sorted, test, side="left")
    ties = np.searchsorted(cal_sorted, test, side="right") - less
    u_bar = np.mean((less + rng.uniform(size=n_q) * ties) / n_p)

    # Var(u_bar) is approximately sigma^2 / n_p, with sigma^2 = sigma_1^2 + n_p / (12 n_q)
    test_sorted = np.sort(test)
    frac_below = 0.5 * (np.searchsorted(test_sorted, cal, side="left")
                        + np.searchsorted(test_sorted, cal, side="right")) / n_q
    sigma_sq = np.var(1.0 - frac_below, ddof=1) + n_p / (12.0 * n_q)

    z = (0.5 - u_bar) / np.sqrt(sigma_sq / n_p)
    return ConformalTestResult(float(z), float(stats.norm.sf(z)))
