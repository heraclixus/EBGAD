# Which score is reported

A run does not produce one score per node. The fitted model gives a bank of them: the equilibrium transport
energy `J*`, the equilibrium ratio `R`, the conditional residual `P`, and the energies and ratios at finite
horizons (`D@t`, `DR@t`). `run_ebgad.py` reports the AUROC and AUPRC of each, and one of them is the *selected*
score: the answer of the run when there are no labels to choose with.

## The default: EQ

`EQ` is the mean of the percentile ranks of `J*` and `R`.

- `J*` is large for a node whose residual carries a large share of the fitted Gaussian energy.
- `R` divides that energy by the squared norm of the node's residual. It is large when the residual, whatever
  its size, lies in directions that the graph geometry makes expensive.

These are the two readings of the model at equilibrium, and they are not interchangeable: on the benchmarks below
they differ by up to 29 AUROC points on the same graph, in either direction. `EQ` does not choose between them: it
ranks a node high when both do.

```bash
python run_ebgad.py --dataset weibo --pca 64                   # selected: EQ
python run_ebgad.py --dataset weibo --pca 64 --select "J*"     # any score of the run, by name
python run_ebgad.py --dataset weibo --pca 64 --select excess   # the excess-mass rule
```

The result file records the selected score (`selected`), the rule (`selection.rule`) and the pick of the
excess-mass rule (`selection.excess_pick`), whichever was used. All scores are written to `<dataset>_scores.npz`.

## On the benchmarks

AUROC (%), label-free runs with one command for every dataset, `python run_ebgad.py --dataset NAME --pca 64`
(the PCA applies only to feature matrices wider than 64). "Modes" is the number of Laplacian eigenmodes in the
model: all but the nullspace up to 20,000 nodes and on YelpChi, whose graph is a union of small components, and
the lowest 500, 300 or 128 on the larger graphs. The last column is the best member of the bank, which only the
labels can identify: a reference, not a method.

| Dataset | Nodes | Modes | EQ (default) | J* | R | Excess-mass pick | Best member |
|---|---|---|---|---|---|---|---|
| Weibo | 8,405 | 8,403 | 80.2 | 92.6 | 63.3 | 68.9 (`DR@0.001`) | 94.8 (`D@0.001`) |
| Reddit | 10,984 | 10,981 | 44.9 | 47.5 | 45.4 | 44.4 (`DR@0.03`) | 49.8 (`DR@0`) |
| Amazon | 10,224 | 9,893 | 69.6 | 67.4 | 62.9 | 43.5 (`DR@1e-05`) | 67.8 (`D@0`) |
| YelpChi | 23,831 | 16,523 | 46.2 | 57.0 | 36.3 | 25.3 (`DR@1e-05`) | 72.4 (`P`) |
| BlogCatalog | 5,196 | 5,195 | 57.9 | 57.8 | 56.3 | 44.6 (`DR@0.03`) | 57.8 (`J*`) |
| Facebook | 1,081 | 1,080 | 80.9 | 64.2 | 81.9 | 21.1 (`DR@0.2`) | 87.3 (`DR@0`) |
| ACM | 16,484 | 16,459 | 71.9 | 75.4 | 66.1 | 68.4 (`DR@0`) | 76.7 (`SCAN-E`) |
| Tolokers | 11,758 | 11,757 | 46.0 | 47.2 | 47.0 | 49.1 (`DR@0.001`) | 51.9 (`SCAN-R`) |
| Questions | 48,921 | 499 | 53.8 | 55.9 | 51.4 | 58.7 (`P`) | 58.7 (`P`) |
| T-Finance | 39,357 | 496 | 83.3 | 81.6 | 80.1 | 86.4 (`DR@1e-05`) | 86.4 (`DR@1e-05`) |
| Elliptic | 203,769 | 251 | 67.3 | 58.6 | 74.4 | 58.6 (`J*`) | 82.4 (`SCAN-R`) |
| Elliptic++ | 203,769 | 251 | 66.5 | 58.2 | 73.6 | 11.9 (`P`) | 81.2 (`SCAN-R`) |
| DGraph | 3,700,550 | 127 | 47.4 | 45.0 | 49.8 | 34.6 (`P`) | 57.2 (`SCAN-R`) |
| **Mean** | | | 62.8 | 62.2 | 60.7 | 47.4 | 71.1 |
| **Below 50** | | | 4 of 13 | 3 of 13 | 4 of 13 | 8 of 13 | 1 of 13 |
| **Lowest** | | | 44.9 | 45.0 | 36.3 | 11.9 | 49.8 |

On average `EQ` (62.8) and `J*` (62.2) are level, `R` is at 60.7, and the excess-mass rule at 47.4: its pick is
below 50 on 8 of the thirteen graphs, which means it ranks the anomalies the wrong way there (down to 11.9 on
Elliptic++). That rule was the default before `EQ`.

What `EQ` buys over choosing one reading is a bound on the damage. It is never more than 12.4 points below the
better of `J*` and `R` (Weibo), while `J*` alone falls 17.7 short (Facebook) and `R` alone 29.3 (Weibo); averaged
over the graphs the shortfall is 3.6, 4.1 and 5.7 points. `EQ` is above both readings on 3 graphs, between them on
8 and below both on 2.

It does not repair the graphs where neither reading works: `EQ` is below 50 on Reddit (44.9), YelpChi (46.2),
Tolokers (46.0), DGraph (47.4). The best member of the bank is 8.3 points above `EQ` on average, and it is a
different member on almost every graph (8 distinct ones here), which is the selection problem in one line.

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
- **A few labels.** `--label-frac` lets labeled nodes replace the selected score when they show, with
  statistical significance, that something else ranks better (`docs/partial_labels.md`).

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
