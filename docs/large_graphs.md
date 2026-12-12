# Graphs above 20,000 nodes

Up to 20,000 nodes a run computes every eigenpair of the graph Laplacian. Above that it computes the lowest
ones only: 500 up to 100,000 nodes, 300 up to 500,000, 200 up to a million, 128 beyond (`--k` sets the number,
`--k full` asks for all of them). This page says what the truncation does to the model, what the package does
about it, and what it costs.

## What is truncated, and what is not

The model has three parts, and the computed modes enter each of them differently.

- **The scores** are sums over the computed modes, with the energy outside them treated as isotropic
  (`--rough isotropic`). This is unchanged.
- **The template** `m = (gamma^2 I + L)^-1 x` is evaluated through the computed modes, so on a truncated run it
  is the low-rank part of the model's template. The scores are built around the residual `x - m` of that
  template, and it is unchanged too.
- **The fit**. The likelihood that fits `rho`, `kappa` and chooses the bandwidth `gamma` is a sum over all
  modeled modes. Evaluated on the computed modes alone it gives another fit than the full spectrum does. This is
  what the package now corrects: a truncated run is fitted by the likelihood over the whole spectrum
  (`ebgad/wholefit.py`), with no eigenpair beyond those already computed.

## The fit over the whole spectrum

The fitted precision is `q(lam) = a + b lam` with `a = rho kappa^2 + 1 - rho` and `b = rho`, and the likelihood
needs two sums over the modes outside the nullspace:

- `sum S_j q_j = a (||delta||^2 - nullspace part) + b trace(delta^T L delta)`, where `delta` is the residual of
  the exact template. The template costs one sparse linear solve per feature column (conjugate gradients on
  `gamma^2 I + L`, a few dozen iterations), and the sum one sparse product.
- `sum log q_j` is exact on the computed modes. On the others it is estimated by stochastic Lanczos quadrature
  restricted to their complement: 30 random sign vectors, 80 Lanczos steps each. The quadrature depends on the
  graph only. It is computed once, stored next to the cached spectrum, and serves every `rho`, `kappa` and
  bandwidth.

Both are exact identities for this precision family; only the log-determinant of the uncomputed modes is an
estimate, and it is accurate: on T-Finance, where all 39,357 eigenvalues were computed for the comparison, the
estimate for the 38,857 uncomputed modes differs from the exact value by at most 0.44 on values between 83 and
232,908, over the whole grid of `kappa`.

```bash
python run_ebgad.py --dataset t_finance --pca 64               # fit over the whole spectrum (default)
python run_ebgad.py --dataset t_finance --pca 64 --fit modes   # fit on the computed modes, as in the paper's code
```

The result file records which was used (`fit`: `whole` or `modes`) and, per bandwidth, what the computed modes
alone would have fitted (`gamma_profile[i].modes_fit`). With a full spectrum the two likelihoods are the same sum
and `fit` is `modes`. The whole-spectrum fit applies to the default template (`--template low`) with the
nullspace left out of the model (the default); other settings fall back to the computed modes.

## What it changes

| Dataset | Nodes | Modes computed | Fit on the computed modes (gamma, rho, kappa) | Fit over the whole spectrum | EQ | AUPRC of EQ | J* | R |
|---|---|---|---|---|---|---|---|---|
| Questions | 48,921 | 500 | 1, 0.119, 20 | 0.7, 0.018, 20 | 53.8 -> 54.0 | 3.5 -> 4.3 | 55.9 -> 56.0 | 51.4 -> 51.7 |
| T-Finance | 39,357 | 500 | 0.2, 1.000, 0 | 0.2, 1.000, 0.5 | 83.3 -> 84.9 | 32.2 -> 42.1 | 81.6 -> 82.9 | 80.1 -> 83.4 |
| Elliptic | 203,769 | 300 | 1, 1.000, 20 | 1, 0.010, 20 | 67.3 -> 67.3 | 16.7 -> 16.7 | 58.6 -> 58.6 | 74.4 -> 74.4 |
| Elliptic++ | 203,769 | 300 | 1, 1.000, 20 | 1, 0.010, 20 | 66.5 -> 66.5 | 16.5 -> 16.5 | 58.2 -> 58.2 | 73.6 -> 73.6 |
| DGraph | 3,700,550 | 128 | 1, 1.000, 20 | 1, 0.008, 20 | 47.4 -> 47.4 | 1.2 -> 1.2 | 45.0 -> 45.0 | 49.8 -> 49.8 |

AUROC (%) unless marked, `--fit modes` then the default, on the five benchmark graphs above 20,000 nodes. The
fit differs on every one of them, and on Questions and T-Finance the scores move with it (Questions +0.2,
T-Finance +1.6 points of `EQ`, and 10 points of average precision on T-Finance). On Elliptic, Elliptic++ and
DGraph they do not: both fits give a nearly flat precision there (`kappa` = 20 puts the level of `q` far above
its slope), and a flat precision ranks the nodes the same way whatever `rho` is. The mean of `EQ` over the five
graphs goes from 63.6 to 64.0.

The extra cost is the conjugate-gradient solves (seconds to a few minutes per bandwidth) and, once per graph,
the quadrature: under three minutes up to 200,000 nodes, about a quarter of an hour on DGraph's 3.7 million.

## All modes above 32,766 nodes

`--k full` computes every eigenpair whatever the size. The LAPACK routine behind `torch.linalg.eigh` takes its
workspace size as a 32-bit integer and fails above 32,766 nodes without a usable message. The package then calls
numpy's eigensolver instead, which runs the same divide-and-conquer routine with 64-bit integers when numpy is
linked against such a LAPACK (the wheels from PyPI are; `ebgad.prep.numpy_lapack_is_64bit()` tells). Otherwise it
falls back to scipy's `evr` driver, which needs little workspace but can take many hours on a graph with large
groups of equal eigenvalues. A dense eigendecomposition needs about `4 n^2` numbers of memory.

The two benchmark graphs between 32,766 and 50,000 nodes with every eigenpair (`--k full`), next to the two
truncated runs. The eigendecomposition of Questions took just under three hours on 24 threads of a busy machine,
with 94 GB of memory at the peak.

| Dataset | Nodes | 500 modes, fit on them | 500 modes, fit over the whole spectrum | all modes |
|---|---|---|---|---|
| Questions | 48,921 | `EQ` 53.8 (gamma 1, rho 0.119, kappa 20) | `EQ` 54.0 (gamma 0.7, rho 0.018, kappa 20) | `EQ` 56.0 (gamma 0.7, rho 0.018, kappa 20) |
| T-Finance | 39,357 | `EQ` 83.3 (gamma 0.2, rho 1.000, kappa 0) | `EQ` 84.9 (gamma 0.2, rho 1.000, kappa 0.5) | `EQ` 85.3 (gamma 0.2, rho 1.000, kappa 0.5) |

On both graphs the fit over the whole spectrum from 500 modes is the fit of the full spectrum: the same
bandwidth, the same `kappa`, and `rho` equal to the third decimal. What remains between the truncated run and
the full one is in the scores, which see 500 modes and treat the rest as isotropic: 0.4 points of `EQ` on
T-Finance and 2.0 on Questions. Nothing in the package addresses that part; it would need the scores themselves
evaluated over every mode.

## What was tried and is not in the package

- **More low modes.** On T-Finance the scores are the same with 1,000, 2,000, 5,000 or 10,000 exact modes as
  with 500 (`EQ` within 0.3 points); the difference to the full spectrum was the fit.
- **The exact template for the scores as well.** It moves the residual a long way (on Questions and DGraph the
  template built from the computed modes is 98% and 99.5% away from the exact one), but the scores, which treat
  everything outside the computed modes as isotropic, did not improve with it: `EQ` fell by 0.3 points on
  average over the five graphs. So the exact template is used where it is needed for the likelihood, and the
  scores keep the residual they were built around.

## Tests

`tests/test_wholefit.py` checks the solved template against the spectral one, the quadrature against the exact
eigenvalues, the likelihood against the sum over a full spectrum, and that a run on 100 modes of a 1,500-node
graph gets the fit of the full spectrum.
