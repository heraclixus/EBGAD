# EB-GAD

Official code for the NeurIPS 2026 paper **"Graph Anomaly Detection as Finite-Horizon Control: Training-Free
Scoring via Empirical Bayes"**. The `main` branch holds the package; the scripts behind the paper's tables and
figures are kept at the tag [`neurips2026`](https://github.com/heraclixus/EBGAD/tree/neurips2026).

EB-GAD is a training-free detector of anomalous nodes in attributed graphs. It models normal node features as a
graph Ornstein-Uhlenbeck (GOU) relaxation toward a graph-filtered template, fits the graph precision of that
process by empirical Bayes on the residual field, and scores every node by the closed-form transport energy needed
to reach its observed features. No neural network is trained, and labels are used only to report metrics.

## Repository layout

| Path | Content |
|---|---|
| `ebgad/` | The EB-GAD package: spectrum and template (`prep`), empirical-Bayes fit (`fit`, and `wholefit` for graphs whose spectrum is truncated), transport score bank (`scores`), exact per-node null distributions (`nulls`), label-free selection (`select`, `twogroups`), hierarchical scale prior and marginal surprise (`hier`, `surprise`). |
| `docs/selection.md` | Which score a run reports when there are no labels, and what each choice gives on the benchmarks. |
| `docs/benchmarks/` | Result files of the benchmark runs behind the tables in `docs/`: label-free, with edge weights, with a few labels. |
| `run_ebgad.py` | Entry point of the package: load, preprocess, fit, score, select, report. |
| `soc/`, `bridge/` | Core that the package builds on: the residual template, the affinity operators and the empirical-Bayes prior optimizer (`soc/`); graph operators, spectra and the PCA encoder (`bridge/`). The package names are historical. |
| `baselines/` | Runners for the baselines. Third-party code is not redistributed, see `baselines/README.md`. |
| `ebgad/ebsmooth.py`, `ebgad/edgeleg.py`, `docs/ebsmooth.md` | Matrix-free EB smoothing (no eigendecomposition, exact null) and the edge statistic. |
| `docs/weighted_graphs.md` | Graphs with edge weights: how to give them and what they change. |
| `docs/large_graphs.md` | Above 20,000 nodes: what a truncated spectrum changes, the fit over the whole spectrum, and `--k full` on large graphs. |
| `ebgad/labels.py`, `docs/partial_labels.md` | Using a few labels: the labels choose between the label-free score and models fitted on them, with a check on the labeled nodes before anything is replaced. |
| `ebgad/experiments/` | Diagnostics, gates and runners for the package, indexed in its README. |
| `tools/` | Dataset converters, and `edge_stats.py`: what weight information a graph holds. |
| `tests/` | Tests on small synthetic graphs, with the reference outputs they must reproduce. |
| `data_utils.py`, `eval_utils.py` | Dataset loading and metrics. |
| `DATA.md` | How to obtain the datasets. |

## Installation

Install PyTorch and PyTorch Geometric for your platform first, then the package:

```bash
git clone https://github.com/heraclixus/EBGAD && cd EBGAD
pip install -e .                 # pip install -e ".[baselines]" adds PyOD
```

`pip install -r requirements.txt` installs the dependencies without the package; the scripts then need the
repository root on the path (`export PYTHONPATH=$PWD`). Tested on CPU with Python 3.12, torch 2.3.1,
torch_geometric 2.6.1, numpy 2.3.5, scipy 1.16.0, scikit-learn 1.7.1, pygod 1.1.0 and pyamg 5.3.0.

## Quick start

Run every command from the repository root. The PyGOD datasets download themselves on first use; the others are
described in `DATA.md`.

```bash
# a 124-node graph with the two gates, a few seconds
python run_ebgad.py --dataset disney --permute-check --null-check 30 --out results/ebgad
```

`run_ebgad.py` prints the AUROC and AUPRC of every statistic of the bank, the selected score and the
selection-free scan, and writes `<out>/<dataset>.json` and `<out>/<dataset>_scores.npz` (every reported score per
node). `--permute-check` reruns the pipeline on a randomly relabeled copy of the graph and reports the rank
agreement of every score, which must not depend on the node order. Nodes the model cannot tell apart get the
same score: scores that agree up to rounding are made equal, so such nodes share a rank instead of being ordered
by rounding error, which changes with the number of threads. `--null-check B` compares the closed-form null
distributions with `B` Monte Carlo draws from the fitted model. `python run_ebgad.py --help` lists the options
(template family, bandwidth and precision grids, PCA, spectrum truncation, large-graph options). On a graph of ten
thousand nodes the first run computes the full spectrum and caches it under `cache/`; with both gates it takes
several minutes.

The selected score is `EQ`, the mean percentile rank of the equilibrium energy `J*` and the equilibrium ratio
`R`; `--select NAME` reports another score of the run, and `--select grid` the same combination averaged over
every bandwidth of the grid. `docs/selection.md` explains the choice and shows what each gives on the benchmark
graphs.

Above 20,000 nodes only the lowest eigenmodes are computed. The model is still fitted by the likelihood over the
whole spectrum, which needs no further eigenvectors (`docs/large_graphs.md`).

The defaults of `run_ebgad.py` are those of the package, not the per-dataset configurations of the paper: the
numbers of the paper come from the scripts at the `neurips2026` tag.

## The paper's experiments

The scripts behind the paper's tables and figures are not on `main`. They are kept, with the code they ran on, at
the tag `neurips2026`:

```bash
git checkout neurips2026
```

At that tag, `camera_ready/README.md` gives the commands that regenerate the paper's numbers and
`neurips2026/README.md` lists every experiment script with a one-line description.

## Matrix-free EB smoothing

`ebgad/ebsmooth.py` is a variant that needs no eigendecomposition. Features are modeled as a graph-smooth field
observed through white noise, the template is the posterior mean of the field, and its bandwidth is fitted by
marginal likelihood with block conjugate gradients, stochastic Lanczos quadrature and an algebraic multigrid
preconditioner. The residual scale of every node has an exact chi-squared null. `docs/ebsmooth.md` has the details.

```bash
PYTHONPATH=. python ebgad/experiments/ebsmooth_run.py reddit --seed 0 --permute-check --out results/ebsmooth/seed0
```

`ebgad/edgeleg.py` adds a statistic that costs one pass over the edges and no solve: the similarity of a node to
each of its neighbors, standardized on the population of edges.

```bash
PYTHONPATH=. python ebgad/experiments/edge_leg_run.py reddit --out results/edge_leg
```

## Weighted graphs

Edge weights make the graph operator the Laplacian of the weighted graph; the fit and the scores are otherwise
unchanged. Weights come with the graph (an `edge_weight` array in a graph file) or are derived from it:

```bash
python run_ebgad.py --dataset my_graph.npz                    # uses edge_weight if the file has it
python run_ebgad.py --dataset weibo --edge-weights count      # reciprocated or repeated edges weigh more
python run_ebgad.py --dataset weibo --graph affinity          # weigh every edge by the similarity of its two nodes
python tools/edge_stats.py weibo                              # what weight information the stored graph holds
```

`--edge-weights none` ignores stored weights and `--weight-reduce max|add|mean` says how the two directions of a
pair combine. `docs/weighted_graphs.md` has the rules, the edge structure of every benchmark graph (none stores
numeric weights) and the results with derived weights on all of them.

## A few labels

The pipeline needs no labels. When some nodes are labeled, `--label-frac` uses them: a logistic regression over
the bank of scores is fitted on the labeled nodes, and it replaces the label-free selection when its
cross-validated AUROC on them is better (paired comparison on the same nodes). With fewer than five labeled
anomalies nothing changes.

```bash
python run_ebgad.py --dataset weibo --pca 64 --label-frac 0.05      # label 5% of the nodes at random, evaluate on the rest
python run_ebgad.py --dataset my_graph.npz --label-frac 1           # use every label stored in the file (y = 1, 0; -1 unknown)
```

`--label-features` also offers two models that see the node features: a logistic regression on the scores and
the features, and a random forest on the scores, the features and their neighbor means. `--label-alpha 0.05`
asks for strong evidence before anything is replaced. `--label-field` is an option: the fitted models then also
see the labels smoothed over the graph by the model's own template operator, with a node's own label left out
of its own columns; with `--label-times`, for labels older than the nodes to be scored, a node sees only the
labels of nodes that appeared before it. The final score is written as `LABELS` beside the label-free scores.
`docs/partial_labels.md` has the rule and the measurements on every benchmark graph, from 0.5% to 20% of the
nodes labeled, next to a plain random forest that uses none of the scores. Those measurements label a random
sample of the nodes; the page says what that leaves out.

## Tests

```bash
pip install -e ".[test]"
pytest
```

The tests run the pipeline on the two synthetic graphs of `tests/fixtures` and compare every score with the
reference outputs stored beside them, so a change that moves a number is noticed. They also cover the weighted
operators, the count of the Laplacian nullspace, the fit of truncated spectra, the selection and the use of
labels. They take a minute or two.

## Baselines

```bash
python baselines/run_pyod_baselines.py --datasets weibo --methods LOF DIF
python baselines/run_graph_baselines.py --datasets weibo --methods DOMINANT AnomalyDAE CONAD CoLA ANOMALOUS
```

Every baseline is read in the anomaly-score direction fixed by its implementation, and none is tuned on labels.
`baselines/README.md` covers TAM, DiffGAD, FreeGAD, SmoothGNN, PREM and GADAM, whose code is cloned separately.

## Citation

The BibTeX entry will be added with the camera-ready version of the paper.
