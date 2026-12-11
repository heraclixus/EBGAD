# Weighted graphs

By default every linked pair of nodes counts the same. With edge weights the graph operator becomes the Laplacian
of the weighted graph,

    L = I - D^-1/2 W D^-1/2,    D = diag(sum_j W_ij),

and nothing else changes: the template, the empirical-Bayes fit, the scores and their null distributions only see
the eigenpairs of `L`. A heavy edge pulls the template of a node toward that neighbor more, and a disagreement
across it costs more.

## Giving weights

- **A graph file.** Add `edge_weight` (E,) to the `.npz` file, one nonnegative number per column of `edge_index`
  (see `DATA.md`). `run_ebgad.py --dataset graph.npz` then uses the weights.
- **A `.mat` file** whose adjacency holds values other than 1 keeps them as weights.
- **In Python.** `ebgad.prep.prepare(..., edge_weight=w, weight_reduce="max")`, or the builders
  `bridge.graph_ops.compute_laplacian` and `compute_sparse_laplacian`, and `ebgad.ebsmooth.laplacian_csr`, which
  take `edge_weight` and `reduce`.

`run_ebgad.py` and `ebgad/experiments/ebsmooth_run.py` share two options:

| Option | Meaning |
|---|---|
| `--edge-weights auto` (default) | use the weights stored with the graph, if any |
| `--edge-weights none` | ignore them: every linked pair weighs 1 |
| `--edge-weights count` | every stored entry of a pair counts 1, so a reciprocated or repeated edge weighs more |
| `--weight-reduce max\|add\|mean` | how the stored entries of a pair combine into its weight (default `max`) |

The result file records what was used (`edge_weights`, `weight_reduce`).

## Rules

- The operator needs a symmetric graph. All stored entries of a pair {i, j}, in both directions and including
  repeats, are combined by `--weight-reduce`: the largest (`max`), the sum (`add`) or the average (`mean`).
- Weights of all 1 with `max` give exactly the unweighted graph. With `add` they count the entries, which is
  what `--edge-weights count` does.
- A weight of zero is the same as no edge. Negative or non-finite weights are rejected.
- Only ratios matter: multiplying every weight by a constant leaves `L` unchanged.
- The weights enter both graph operators (`--graph original` and `--graph affinity`, where the feature-affinity
  factor multiplies them) and the node weights of the affinity template.
- Two things stay unweighted: the graph statistics that set the default bandwidth grid (feature homophily and
  edge density), and the edge statistic of `ebgad/edgeleg.py`.

## What to expect

None of the benchmark graphs ships numeric edge weights: every adjacency value in the files is 1. Some carry
information that can serve as a weight. Weibo is a directed follow graph in which 8.1% of the linked pairs are
reciprocated, DGraph has an edge type and a timestamp per edge, and Amazon and YelpChi were built from three
relations each.

On Weibo, counting reciprocated links twice changes little:

```bash
python run_ebgad.py --dataset weibo --pca 64 --gammas 0.5 --subspace legacy --edge-weights none    # J* 95.1
python run_ebgad.py --dataset weibo --pca 64 --gammas 0.5 --subspace legacy --edge-weights count   # J* 95.3
PYTHONPATH=. python ebgad/experiments/ebsmooth_run.py weibo --bands 0 --edge-weights none          # DEV 65.8
PYTHONPATH=. python ebgad/experiments/ebsmooth_run.py weibo --bands 0 --edge-weights count         # DEV 64.3
```

(AUROC, equilibrium score `J*` of the spectral pipeline and upper-tail score of the smoothing variant.) Keeping
only the reciprocated links instead loses six points on `J*`, so the one-way links carry signal there. Weights
that encode real interaction strength, such as transaction amounts or counts, are the intended use; they were not
available for the benchmarks.

## Tests

`tests/test_weighted.py` checks the builders against a brute-force weighted adjacency, that unit weights
reproduce the unweighted operators and scores exactly, that a zero weight equals a removed edge, that scores do
not depend on the node order, and that the loaders keep weights aligned with the edges.
