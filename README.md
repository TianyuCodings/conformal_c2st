# Conformal C2ST

Official code for the ICML 2026 paper

> **Conformal C2ST: Turning weak classifiers into strong two-sample tests**<br>
> Vansh Bansal\*, Tianyu Chen\*, James G. Scott<br>
> International Conference on Machine Learning (ICML), 2026<br>
> [[Paper]](https://proceedings.mlr.press/v306/bansal26a.html) [[arXiv]](https://arxiv.org/abs/2507.17026)<br>
> \*Equal contribution

A classifier two-sample test (C2ST) asks whether two samples come from the same distribution by training a classifier to tell them apart and checking whether its accuracy beats chance, so its power depends on how good the classifier is. Building on Hu & Lei (2024), Conformal C2ST uses the classifier only as a score. Each sample from Q becomes a conformal p-value by ranking its score among the scores of calibration samples from P. Under H0: P = Q these p-values are exactly Uniform(0, 1) for any classifier; under the alternative they concentrate near 0. Only the ranking of the scores matters, so even weak or poorly calibrated classifiers give powerful tests.

## Installation

```bash
git clone https://github.com/TianyuCodings/conformal_c2st.git
cd conformal_c2st
pip install -r requirements.txt
```

The whole algorithm is in [`conformal_c2st.py`](conformal_c2st.py), which needs only `numpy` and `scipy`. `scikit-learn` is used by the example.

## Usage

```python
from conformal_c2st import conformal_uniform_test, conformal_multiple_test

# score(x): any function that is larger for samples that look like P,
# e.g. a classifier's predicted probability that x comes from P.

# x_p_cal: n_q * m samples from P, x_q: n_q samples from Q
result = conformal_uniform_test(score(x_p_cal), score(x_q))

# x_p: n_p samples from P, x_q: n_q samples from Q
result = conformal_multiple_test(score(x_p), score(x_q))

print(result.pvalue)  # reject H0: P = Q if below the significance level
```

| Test | Samples from P | Samples from Q | Validity | Statistic |
|---|---|---|---|---|
| `conformal_uniform_test` | n_q × m (fresh calibration set per Q sample) | n_q | exact, in finite samples | Kolmogorov-Smirnov test of the n_q conformal p-values against Uniform(0, 1) |
| `conformal_multiple_test` | n_p (one shared calibration set) | n_q | asymptotic | standardized mean conformal p-value, one-sided normal test |

The multiple test uses the same n_p + n_q samples as a standard C2ST. The uniform test needs more samples from P but is valid for any sample size.

Notes:
- Train the classifier on data that is **not** passed to the tests.
- Scores must be **larger for P**. Both tests use this orientation, and the multiple test is one-sided.
- To check a posterior approximation q(θ | y) against the true posterior, take P = p(y) p(θ | y) (simulator) and Q = p(y) q(θ | y), and score the pairs x = (θ, y).

## Example

[`example.py`](example.py) compares P = N(0, I) with Q = N(δ e₁, I) in 10 dimensions, trains a small MLP, and estimates how often each test rejects over 200 repetitions:

```bash
python example.py
```

```
delta = 0.0 (H0 true), rejection rate at alpha = 0.05:
  conformal uniform test:  0.035
  conformal multiple test: 0.055
delta = 0.5 (H1 true), rejection rate at alpha = 0.05:
  conformal uniform test:  0.975
  conformal multiple test: 0.965
```

## Citation

If you find this code useful, please cite our paper:

```bibtex
@inproceedings{bansal2026conformal,
  title     = {Conformal {C2ST}: Turning weak classifiers into strong two-sample tests},
  author    = {Bansal, Vansh and Chen, Tianyu and Scott, James G.},
  booktitle = {Proceedings of the 43rd International Conference on Machine Learning},
  series    = {Proceedings of Machine Learning Research},
  volume    = {306},
  pages     = {6325--6352},
  publisher = {PMLR},
  year      = {2026}
}
```
