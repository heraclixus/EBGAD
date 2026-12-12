# Which score is reported

A run does not produce one score per node. The fitted model gives a bank of them: the equilibrium transport
energy `J*`, the equilibrium ratio `R`, the conditional residual `P`, and the energies and ratios at finite
horizons (`D@t`, `DR@t`). The bank also holds `J*`, `R` and `P` at the bandwidths of the grid that the
likelihood did not choose, named `J*@g0.5` and so on. `run_ebgad.py` reports the AUROC and AUPRC of each, and
one of them is the *selected* score: the answer of the run when there are no labels to choose with.

## The default: EQ

`EQ` is the mean of the percentile ranks of `J*` and `R`.

- `J*` is large for a node whose residual carries a large share of the fitted Gaussian energy.
- `R` divides that energy by the squared norm of the node's residual. It is large when the residual, whatever
  its size, lies in directions that the graph geometry makes expensive.

These are the two readings of the model at equilibrium, and they are not interchangeable: on the benchmarks
below they differ by up to 29 AUROC points on the same graph, in either direction. `EQ` does not choose between
them: it ranks a node high when both do.

```bash
python run_ebgad.py --dataset weibo --pca 64                   # selected: EQ
python run_ebgad.py --dataset weibo --pca 64 --select grid     # EQ-G: EQ averaged over the bandwidths of the grid
python run_ebgad.py --dataset weibo --pca 64 --select "J*"     # any score of the run, by name
python run_ebgad.py --dataset weibo --pca 64 --select excess   # the excess-mass rule
```

The result file records the selected score (`selected`), the rule (`selection.rule`) and the pick of the
excess-mass rule (`selection.excess_pick`), whichever was used. All scores are written to
`<dataset>_scores.npz`.

## On the benchmarks

AUROC (%), label-free runs with one command for every dataset, `python run_ebgad.py --dataset NAME --pca 64`
(the PCA applies only to feature matrices wider than 64). "Modes" is the number of Laplacian eigenmodes in the
model: all but the nullspace up to 20,000 nodes and on YelpChi, whose graph is a union of small components, and
the lowest 500, 300 or 128 on the larger graphs (`docs/large_graphs.md`). `EQ-G` is the option of the next
section. The last column is the best member of the bank, which only the labels can identify: a reference, not a
method.

| Dataset | Nodes | Modes | EQ (default) | EQ-G | J* | R | Excess-mass pick | Best member |
|---|---|---|---|---|---|---|---|---|
| Weibo | 8,405 | 8,403 | 80.2 | 88.8 | 92.6 | 63.3 | 68.9 (`DR@0.001`) | 95.6 (`J*@g0.2`) |
| Reddit | 10,984 | 10,981 | 44.9 | 58.1 | 47.5 | 45.4 | 44.4 (`DR@0.03`) | 62.1 (`P@g2`) |
| Amazon | 10,224 | 9,893 | 69.6 | 67.6 | 67.4 | 62.9 | 43.5 (`DR@1e-05`) | 75.8 (`J*@g1`) |
| YelpChi | 23,831 | 16,523 | 46.2 | 47.8 | 57.0 | 36.3 | 25.3 (`DR@1e-05`) | 73.2 (`R@g1`) |
| BlogCatalog | 5,196 | 5,195 | 57.9 | 60.1 | 57.8 | 56.3 | 44.6 (`DR@0.03`) | 75.1 (`J*@g0.5`) |
| Facebook | 1,081 | 1,080 | 80.9 | 85.8 | 64.2 | 81.9 | 21.1 (`DR@0.2`) | 89.2 (`R@g0.5`) |
| ACM | 16,484 | 16,459 | 71.9 | 68.0 | 75.4 | 66.1 | 68.4 (`DR@0`) | 78.4 (`J*@g1`) |
| Tolokers | 11,758 | 11,757 | 46.0 | 46.5 | 47.2 | 47.0 | 49.1 (`DR@0.001`) | 56.4 (`R@g1`) |
| Questions | 48,921 | 499 | 54.0 | 53.9 | 56.0 | 51.7 | 58.5 (`P`) | 60.7 (`D@1e-05`) |
| T-Finance | 39,357 | 496 | 84.9 | 84.7 | 82.9 | 83.4 | 86.9 (`DR@1e-05`) | 86.9 (`DR@1e-05`) |
| Elliptic | 203,769 | 251 | 67.3 | 65.5 | 58.6 | 74.4 | 58.6 (`J*`) | 82.4 (`SCAN-R`) |
| Elliptic++ | 203,769 | 251 | 66.5 | 64.8 | 58.2 | 73.6 | 11.9 (`P`) | 81.2 (`SCAN-R`) |
| DGraph | 3,700,550 | 127 | 47.4 | 46.8 | 45.0 | 49.8 | 34.6 (`P`) | 57.2 (`SCAN-R`) |
| **Mean** | | | 62.9 | 64.5 | 62.3 | 60.9 | 47.4 | 74.9 |
| **Below 50** | | | 4 of 13 | 3 of 13 | 3 of 13 | 4 of 13 | 8 of 13 | 0 of 13 |
| **Lowest** | | | 44.9 | 46.5 | 45.0 | 36.3 | 11.9 | 56.4 |

On average `EQ` (62.9) and `J*` (62.3) are close, `R` is at 60.9, and the excess-mass rule at 47.4: its pick is
below 50 on 8 of the thirteen graphs, which means it ranks the anomalies the wrong way there (down to 11.9 on
Elliptic++). That rule was the default before `EQ`.

What `EQ` buys over choosing one reading is a bound on the damage. It is never more than 12.3 points below the
better of `J*` and `R` (Weibo), while `J*` alone falls 17.7 short (Facebook) and `R` alone 29.3 (Weibo);
averaged over the graphs the shortfall is 3.6, 4.2 and 5.5 points. `EQ` is above both readings on 3 graphs,
between them on 8 and below both on 2.

It does not repair the graphs where neither reading works: `EQ` is below 50 on Reddit (44.9), YelpChi (46.2),
Tolokers (46.0), DGraph (47.4). The best member of the bank is 12.0 points above `EQ` on average, and it is a
different member on almost every graph (9 distinct ones here), which is the selection problem in one line.

## The bandwidth, and `--select grid`

The template is a low-pass of the features with a bandwidth `gamma`, taken from a grid of two or three values
that depends on the graph, and the likelihood chooses among them. That choice is good for the fit and often not
for detection: on 8 of the thirteen graphs `J*` or `R` at another bandwidth of the grid is more than a point
better than at the chosen one. The largest differences:

| Dataset | Score | at the chosen bandwidth | at another one of the grid |
|---|---|---|---|
| YelpChi | `R` | 36.3 (gamma 0.7) | 73.2 (gamma 1) |
| Weibo | `R` | 63.3 (gamma 0.7) | 82.3 (gamma 0.2) |
| BlogCatalog | `J*` | 57.8 (gamma 0.2) | 75.1 (gamma 0.5) |
| Reddit | `R` | 45.4 (gamma 0.7) | 60.4 (gamma 2) |
| Reddit | `J*` | 47.5 (gamma 0.7) | 62.1 (gamma 2) |
| Tolokers | `R` | 47.0 (gamma 0.7) | 56.4 (gamma 1) |

There is no direction in it (the better bandwidth is the smallest of the grid on some graphs and the largest on
others), and the likelihood of the features themselves (`--jacobian on`) does not settle it either: the change
of variables of this template is singular at `lam = 1 - gamma^2`, which penalizes every bandwidth below 1
whatever the data.

`EQ-G` is the hedge over this unknown, as `EQ` is over the choice between `J*` and `R`: the mean percentile rank
of `J*` and `R` at every bandwidth of the grid. Against `EQ` it gains more than a point on 5 graphs (Reddit
+13.2, Weibo +8.6, Facebook +4.9, BlogCatalog +2.2, YelpChi +1.6), loses more than a point on 4 (ACM -3.9,
Amazon -2.0, Elliptic -1.8, Elliptic++ -1.7) and is within a point on the other 4; the mean goes from 62.9 to
64.5. It is an option and not the default because the losses are on graphs where the likelihood's bandwidth is
the good one, and nothing label-free tells the two kinds of graph apart. With a few labels the question
disappears: the scores at every bandwidth are in the bank that the label rule reads (`docs/partial_labels.md`).

## What a label-free selection cannot know

Which reading carries the anomalies depends on what the anomalies are. A node with an unusually large residual
shows in `J*`; a node whose residual is ordinary in size but disagrees with its neighborhood shows in `R`, and
on some graphs the anomalies sit in the *lower* tail of one of the two. Nothing in the unlabeled data says which
case applies. The label-free criteria tried for this choice (excess mass in the upper tail, split-half
reproducibility of the two channels, mixtures with a free majority component, two-groups models on the
calibrated evidence; the scripts are in `ebgad/experiments/`) each failed on several of the benchmark graphs.
`EQ` is a hedge against that, not a solution: it gives up the best reading to avoid the worst.

Two things do settle the choice:

- **Knowing the anomaly type.** `--select NAME` reports the score you name.
- **A few labels.** `--label-frac` lets labeled nodes replace the selected score when a model fitted on them
  ranks better on those nodes (`docs/partial_labels.md`).

## Reproducing the table

```bash
for d in weibo reddit amazon yelpchi blogcatalog facebook acm tolokers questions t_finance elliptic elliptic_plus_plus dgraph; do
  python run_ebgad.py --dataset $d --pca 64 --out results/label_free
done
PYTHONPATH=. python ebgad/experiments/benchmark_table.py results/label_free
```

The result files of these runs are in `docs/benchmarks/label_free/`, so the last command also works on that
folder. Numbers move in the second decimal between platforms (the eigensolvers differ in rounding). On one
platform they repeat to the third decimal whatever the number of threads: nodes the model cannot tell apart have
equal scores in exact arithmetic, and scores that agree up to rounding are made equal (`merge_ties` in
`ebgad/scores.py`), so such nodes share a rank instead of being ordered by rounding error. The twelve smaller
graphs take about an hour together on eight CPU threads; DGraph takes about three hours, nearly all of it in the
eigensolver for the 128 lowest modes of its 3.7 million nodes.