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
| `--edge-weights count` | the weight of a pair is the number of its stored entries, so a reciprocated or repeated edge weighs more |
| `--weight-reduce max\|add\|mean` | how the stored entries of a pair combine into its weight (default `max`) |
| `--graph affinity` | weights derived from the features: every edge is multiplied by the similarity of its two nodes |

The result file records what was used: `edge_weights` is `none`, `data` (stored weights), `count`, or
`count-uniform` when counts were asked for and every pair has the same one; `weight_reduce` is the reduction.

`python tools/edge_stats.py NAME` shows what a stored graph offers: how many pairs are stored both ways or
repeatedly, whether the count varies between pairs, and any stored weights.

## Rules

- The operator needs a symmetric graph. All stored entries of a pair {i, j}, in both directions and including
  repeats, are combined by `--weight-reduce`: the largest (`max`), the sum (`add`) or the average (`mean`).
- Weights of all 1 with `max` give exactly the unweighted graph. With `add` they count the entries.
- `--edge-weights count` is that count with a self-loop counted twice (it is its own reverse), so the weights
  are `A + A^T` for a stored matrix `A`. A graph stored as a symmetric matrix then has the same count on every
  pair, which the normalized Laplacian does not see: the run is the unweighted one, exactly, and is reported as
  `count-uniform`.
- A weight of zero is the same as no edge. Negative or non-finite weights are rejected.
- Only ratios matter: multiplying every weight by a constant leaves `L` unchanged.
- The weights enter both graph operators (`--graph original` and `--graph affinity`, where the feature-affinity
  factor multiplies them) and the node weights of the affinity template.
- `--graph affinity` is itself a weighted graph: the weight of an edge is `w_i w_j max(0, cos(x_i, x_j))`, the
  cosine similarity of the two feature vectors times a trust factor `w` per node (its mean similarity to its
  neighbors, rescaled to [0, 1]). An edge between dissimilar nodes is removed. From 8,000 nodes on this operator
  is decomposed on its lowest modes (500 up to 100,000 nodes, fewer above) unless `--k full` asks for all of them.
- Two things stay unweighted: the graph statistics that set the default bandwidth grid (feature homophily and
  edge density), and the edge statistic of `ebgad/edgeleg.py`.

## What the benchmark graphs hold

None of the thirteen benchmark graphs stores numeric edge weights: every adjacency value in the files is 1.
`tools/edge_stats.py` on each of them, as the pipeline loads it:

| Dataset | Nodes | Stored entries | Linked pairs | Stored both ways | Count varies | Components | Stored weights |
|---|---|---|---|---|---|---|---|
| Weibo | 8,405 | 407,963 | 377,271 | 30,692 (8.1%) | 30,692 pairs | 2 | none |
| Reddit | 10,984 | 157,032 | 78,516 | 78,516 (100.0%) | no | 3 | none |
| Amazon | 10,224 | 351,216 | 175,608 | 175,608 (100.0%) | no | 331 | none |
| YelpChi | 23,831 | 98,630 | 49,315 | 49,315 (100.0%) | no | 7,308 | none |
| BlogCatalog | 5,196 | 345,566 | 172,783 | 172,783 (100.0%) | no | 1 | none |
| Facebook | 1,081 | 55,104 | 27,552 | 27,552 (100.0%) | no | 1 | none |
| ACM | 16,484 | 147,866 | 74,073 | 73,793 (99.6%) | 280 pairs | 25 | none |
| Tolokers | 11,758 | 1,038,000 | 519,000 | 519,000 (100.0%) | no | 1 | none |
| Questions | 48,921 | 307,080 | 153,540 | 153,540 (100.0%) | no | 1 | none |
| T-Finance | 39,357 | 42,445,086 | 21,222,543 | 21,222,543 (100.0%) | no | 4 | none |
| Elliptic | 203,769 | 234,355 | 234,355 | 0 (0.0%) | no | 49 | none |
| Elliptic++ | 203,769 | 234,355 | 234,355 | 0 (0.0%) | no | 49 | none |
| DGraph | 3,700,550 | 4,300,999 | 3,997,260 | 303,739 (7.6%) | 303,739 pairs | 1 | none |

"Stored both ways" counts the pairs with an entry in each direction, and "count varies" the pairs whose number of
stored entries differs from the most common one. Only where the count varies does `--edge-weights count` have
anything to use:

- Weibo: 8.1% of its pairs are stored both ways
- ACM: 280 of its 74,073 pairs are stored one way only
- DGraph: 7.6% of its pairs are stored both ways

The other graphs are stored as symmetric matrices, or, for the two Elliptic graphs, as payment flows without a
single reciprocated pair, and their counts are uniform. The DGraph file also holds a type and a timestamp per
edge, which the loader does not read. Amazon and YelpChi were built from three relations each, but the files
hold the merged graph.

## Results with derived weights

Since no benchmark has weights of its own, the two derived weightings were run on all of them: entry counts
(`--edge-weights count`) and feature affinity (`--graph affinity`). AUROC (%) of the selected score `EQ` and of
the two equilibrium scores, next to the unweighted run of `docs/selection.md`; "same" marks a graph whose counts
are equal on every pair, where the weighted run is the unweighted one.

| Dataset | EQ | count | affinity | J* | count | affinity | R | count | affinity |
|---|---|---|---|---|---|---|---|---|---|
| Weibo | 80.2 | 79.3 | 59.2 | 92.6 | 93.0 | 83.2 | 63.3 | 61.1 | 29.3 |
| Reddit | 44.9 | same | 57.3 | 47.5 | same | 60.1 | 45.4 | same | 48.3 |
| Amazon | 69.6 | same | 62.6 | 67.4 | same | 74.1 | 62.9 | same | 44.2 |
| YelpChi | 46.2 | same | 55.3 | 57.0 | same | 63.4 | 36.3 | same | 45.8 |
| BlogCatalog | 57.9 | same | 67.6 | 57.8 | same | 73.1 | 56.3 | same | 60.6 |
| Facebook | 80.9 | same | 81.7 | 64.2 | same | 60.5 | 81.9 | same | 87.8 |
| ACM | 71.9 | 71.8 | 56.2 | 75.4 | 75.1 | 67.2 | 66.1 | 66.3 | 39.8 |
| Tolokers | 46.0 | same | 43.1 | 47.2 | same | 41.9 | 47.0 | same | 46.8 |
| Questions | 54.0 | same | 62.8 | 56.0 | same | 63.5 | 51.7 | same | 62.4 |
| T-Finance | 84.9 | same | 41.0 | 82.9 | same | 66.0 | 83.4 | same | 19.8 |
| Elliptic | 67.3 | same | 57.5\* | 58.6 | same | 52.0\* | 74.4 | same | 61.9\* |
| Elliptic++ | 66.5 | same | 53.8\* | 58.2 | same | 48.3\* | 73.6 | same | 58.0\* |
| DGraph | 47.4 | 46.4 | 44.5\* | 45.0 | 44.1 | 43.2\* | 49.8 | 48.9 | 45.8\* |
| **Mean** | 62.9 | 62.7 | 57.1 | 62.3 | 62.2 | 61.3 | 60.9 | 60.7 | 50.0 |

\* every computed mode of this run is in the Laplacian nullspace (`degenerate` in its result file).

Entry counts change little where they exist. `EQ`: Weibo 80.2 to 79.3 (`J*` 92.6 to 93.0); ACM 71.9 to 71.8
(`J*` 75.4 to 75.1); DGraph 47.4 to 46.4 (`J*` 45.0 to 44.1). On the other ten graphs the run is the unweighted
one.

Feature affinity is not a free improvement. Over the thirteen graphs it moves `EQ` from 62.9 to 57.1 on average,
with large changes in both directions: up on Reddit +12.4, BlogCatalog +9.8, YelpChi +9.1, Questions +8.8,
Facebook +0.8; down on T-Finance -43.8, Weibo -21.0, ACM -15.7, Elliptic++ -12.7, Elliptic -9.8, Amazon -7.0,
Tolokers -3.0, DGraph -2.9. A likely reason: the affinity weights are computed from the same features that the
model then scores, and they cut the edges between dissimilar nodes, so where the anomalies are the nodes that
disagree with their neighbors the weighting removes the very edges that make them expensive.

Weights that encode interaction strength measured independently of the features, such as transaction amounts or
contact counts, are the intended use of the weighted operator. No benchmark provides them, so that case is
covered by the tests and not by a measurement here.

```bash
python run_ebgad.py --dataset NAME --pca 64 --edge-weights count --out results/count_weights
python run_ebgad.py --dataset NAME --pca 64 --graph affinity --out results/affinity_weights   # add --k full for
                                                # weibo, reddit, amazon, tolokers and acm (8,000 to 20,000 nodes)
PYTHONPATH=. python ebgad/experiments/benchmark_table.py results/label_free \
    --compare results/count_weights results/affinity_weights
```

The affinity runs compute as many modes as the unweighted ones: all of them below 20,000 nodes and on YelpChi,
the lowest 500 or fewer on the larger graphs. Removing edges splits a graph into more components, and every
component of two or more nodes puts one mode into the nullspace, which is not modeled: Questions models 58 of
its 500 computed modes (499 unweighted); T-Finance models 469 of its 500 computed modes (496 unweighted). On
Elliptic, Elliptic++ and DGraph every computed mode is nullspace (300, 300 and 128 modes). Those runs are marked
with a star: they keep the modes, since there is nothing else, and only see which component a node is in.

The result files are in `docs/benchmarks/`; each records the modes it computed (`modes_computed`), how many of
them are nullspace (`null_modes`) and how many it models (`k`).

### In the configuration of the paper

On Weibo with the paper's options, counting reciprocated links twice changes little:

```bash
python run_ebgad.py --dataset weibo --pca 64 --gammas 0.5 --subspace legacy --edge-weights none    # J* 95.1
python run_ebgad.py --dataset weibo --pca 64 --gammas 0.5 --subspace legacy --edge-weights count   # J* 95.3
PYTHONPATH=. python ebgad/experiments/ebsmooth_run.py weibo --bands 0 --edge-weights none          # DEV 65.8
PYTHONPATH=. python ebgad/experiments/ebsmooth_run.py weibo --bands 0 --edge-weights count         # DEV 64.3
```

(AUROC, equilibrium score `J*` of the spectral pipeline and upper-tail score of the smoothing variant.) Keeping
only the reciprocated links instead loses six points on `J*`, so the one-way links carry signal there.

## Tests

`tests/test_weighted.py` checks the builders against a brute-force weighted adjacency, that unit weights
reproduce the unweighted operators and scores exactly, that a zero weight equals a removed edge, that counts on a
symmetric graph change nothing, that scores do not depend on the node order, and that the loaders keep weights
aligned with the edges. `tests/test_spectrum.py` checks that `--k full` reaches the affinity operator.
