"""A minimal example of Conformal C2ST.

P = N(0, I) and Q = N(delta * e_1, I) in d = 10 dimensions.
  1. Train a classifier to separate P (label 1) from Q (label 0).
  2. Use it as a score on fresh samples: larger score = looks more like P.
  3. Run both conformal tests; repeat on fresh samples to estimate how often they reject.
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier

from conformal_c2st import conformal_multiple_test, conformal_uniform_test

warnings.filterwarnings("ignore", category=ConvergenceWarning)

d = 10           # dimension
n_train = 1000   # training samples per distribution
n_q = 500        # test samples from Q (and n_p = 500 calibration samples from P for the multiple test)
m = 10           # calibration samples from P per Q sample (uniform test)
alpha = 0.05     # significance level
n_repeats = 200  # repetitions used to estimate the rejection rate

rng = np.random.default_rng(0)


def sample_p(n):
    return rng.standard_normal((n, d))


def sample_q(n, delta):
    x = rng.standard_normal((n, d))
    x[:, 0] += delta
    return x


for delta in [0.0, 0.5]:
    # 1. train any classifier on data that is not reused for testing
    X = np.vstack([sample_p(n_train), sample_q(n_train, delta)])
    y = np.r_[np.ones(n_train), np.zeros(n_train)]
    clf = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=200, random_state=0).fit(X, y)

    def score(x):
        return clf.predict_proba(x)[:, 1]  # estimated probability that x comes from P

    # 2. and 3. score fresh samples and test, many times
    reject_uniform, reject_multiple = [], []
    for _ in range(n_repeats):
        x_q = sample_q(n_q, delta)
        res_u = conformal_uniform_test(score(sample_p(n_q * m)), score(x_q), rng=rng)
        res_m = conformal_multiple_test(score(sample_p(n_q)), score(x_q), rng=rng)
        reject_uniform.append(res_u.pvalue < alpha)
        reject_multiple.append(res_m.pvalue < alpha)

    print(f"delta = {delta} ({'H0 true' if delta == 0 else 'H1 true'}), rejection rate at alpha = {alpha}:")
    print(f"  conformal uniform test:  {np.mean(reject_uniform):.3f}")
    print(f"  conformal multiple test: {np.mean(reject_multiple):.3f}")
