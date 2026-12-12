# Using a few labels

The pipeline is label-free. In practice a small share of the nodes is often labeled: confirmed fraud cases,
accounts that were reviewed and cleared. `ebgad/labels.py` uses such labels without giving up the label-free
result when the labels are too few to say anything.

## The rule

The label-free run ends with a bank of scores and one selected score, the default. Given labeled nodes
(1 anomaly, 0 normal):

1. A logistic regression on the ranks of the whole bank is fitted on the labeled nodes ("stack"). With
   `--label-features` a second one also takes the node features ("stack+features").
2. Each model is scored on the labeled nodes by cross-validation, so on nodes it was not fitted on.
3. A model replaces the default only if its AUROC on the labeled nodes is significantly higher than the
   default's: the one-sided lower confidence bound of the difference must be positive. The bound uses the paired
   DeLong variance (both scores are evaluated on the same nodes) and a Student-t quantile, with a Bonferroni
   correction when both models are offered.
4. With fewer than five labeled anomalies, or five labeled normal nodes, the default is kept.

So labels override the label-free selection only on strong evidence. If the model wins, it is refitted on every
labeled node and scores all nodes.

## Running it

```bash
# benchmark: label a random 5% of the nodes, evaluate everything on the other 95%
python run_ebgad.py --dataset weibo --pca 64 --label-frac 0.05 --label-seed 0

# your graph: y holds 1 / 0 for the labeled nodes and -1 elsewhere; use every label
python run_ebgad.py --dataset my_graph.npz --label-frac 1
```

The final score is written as `LABELS` in `<dataset>_scores.npz`, with a boolean array `labeled`; the result
file has a `labels` section (what was chosen and why, the labeled-node counts, and the AUROC and AUPRC of every
reading on the nodes that were not labeled).

| Option | Meaning |
|---|---|
| `--label-frac P` | share of the evaluable nodes whose labels are used (1 = all of them) |
| `--label-seed` | seed of the random share |
| `--label-features` | also offer the model on the bank and the node features |
| `--label-alpha` | level of the test, 0.05 by default; 0.5 takes whichever has the better AUROC on the labeled nodes |
| `--label-min` | labeled anomalies, and labeled normal nodes, needed before any override (5) |

In Python: `ebgad.labels.use_labels(scores, default, labeled, y_labeled, features=None)` returns the final score,
the choice and its reason, the candidates with their bounds, and the unguarded readings.

## Measurements

AUROC (%) on the nodes that were not labeled, mean of 20 random draws of the labeled nodes (5 on DGraph, where
even the smallest share labels about 78 anomalies). The labeled share is drawn at random among the nodes that have
a label, so at 1% a graph with 4% anomalies has about four labeled anomalies per 10,000 nodes.

### On the benchmarks

The label-free runs of `docs/selection.md` (one command for every dataset, selected score `EQ`), then
`ebgad/experiments/label_fraction.py` on their score dumps. The rule, at each share of labeled nodes:

| Dataset | Label-free | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|---|
| Weibo | 80.3 | 80.3 | 80.9 | 83.8 | 94.0 | 94.7 | 94.8 |
| Reddit | 44.9 | 44.9 | 45.1 | 46.1 | 47.2 | 48.4 | 50.4 |
| Amazon | 69.6 | 69.6 | 69.6 | 69.6 | 69.8 | 71.9 | 74.6 |
| YelpChi | 46.2 | 54.1 | 63.3 | 73.2 | 75.7 | 76.0 | 76.2 |
| BlogCatalog | 57.8 | 57.8 | 57.8 | 57.8 | 58.0 | 58.8 | 62.1 |
| Facebook | 80.9 | 80.9 | 80.8 | 80.8 | 80.7 | 80.4 | 80.1 |
| ACM | 71.9 | 71.9 | 71.9 | 72.7 | 82.1 | 85.7 | 87.2 |
| Tolokers | 46.0 | 46.0 | 46.4 | 52.6 | 63.9 | 66.2 | 67.4 |
| Questions | 53.8 | 53.9 | 54.5 | 54.7 | 58.8 | 64.3 | 65.4 |
| T-Finance | 83.3 | 83.6 | 83.4 | 84.1 | 85.4 | 87.9 | 88.2 |
| Elliptic | 67.3 | 85.3 | 87.0 | 87.4 | 87.6 | 87.8 | 87.9 |
| Elliptic++ | 66.5 | 86.0 | 87.6 | 88.0 | 88.2 | 88.2 | 88.3 |
| DGraph | 47.4 | 61.4 | 65.7 | 66.2 | 66.2 | 66.4 | 66.5 |

On average over the draws the rule is never below the label-free score, on any graph at any share, and what it
adds grows with the labels. It acts as soon as the labeled anomalies can carry a test: at 0.5%, where the share
already holds five or more labeled anomalies, YelpChi gains 7.9 points, Elliptic gains 18.0 points, Elliptic++
gains 19.5 points, DGraph gains 14.0 points. Facebook never reaches five labeled anomalies (it has 25 in all) and
keeps its label-free score throughout; its row drifts only because the held-out nodes change with the share.

After 20% of the labels the gain is still under five points on Amazon, BlogCatalog, T-Finance: the scores of the
bank hold little that the label-free selection misses there, so labels can re-rank them but not add signal the
scores lack (the node features can, see below).

Gain over the label-free selection, mean over the thirteen datasets, with the worst dataset in brackets:

| Reading | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|
| the rule | +4.6 [+0.0] | +6.0 [+0.0] | +7.8 [+0.0] | +10.9 [+0.0] | +12.4 [+0.0] | +13.4 [+0.0] |
| the rule with `--label-features` | +5.5 [+0.0] | +8.5 [+0.0] | +11.9 [+0.0] | +15.7 [+0.0] | +17.7 [+0.0] | +19.2 [+0.0] |
| the rule with a lower bar (`--label-alpha 0.5 --label-min 2`) | +7.1 [-1.2] | +8.5 [-0.4] | +10.6 [-0.4] | +12.3 [+0.3] | +13.3 [+1.2] | +14.2 [+2.3] |
| best member on the labeled nodes, no test | +6.2 [-9.9] | +7.8 [-6.0] | +8.5 [-4.1] | +9.3 [-2.0] | +9.8 [-1.7] | +10.2 [-1.1] |
| stack, no test | +7.2 [-7.5] | +9.1 [-2.7] | +11.1 [-0.5] | +12.6 [-0.2] | +13.5 [-0.4] | +14.4 [+2.9] |
| stack+features, no test | +8.0 [-23.4] | +9.0 [-22.7] | +9.6 [-20.8] | +11.5 [-20.2] | +13.4 [-23.9] | +15.7 [-21.2] |

The first two rows have no negative entry: the test does what it is for. Without it the stacked model is a little
better on average and worse on single graphs: it loses up to 7.5 points (Amazon at 0.5%), and the best member
chosen on the labeled nodes up to 9.9 (Amazon at 0.5%). The model with the node features, used without the test,
loses up to 23.9 points (Facebook at 10%) and is worse than the tested one on average from 2% of labels on. The
lower bar sits in between: it gains +7.1 at 0.5% where the default gains +4.6, and its worst case is -1.2 points
(Amazon at 0.5%).

With `--label-features` the rule is also offered a model on the bank and the node features:

| Dataset | Label-free | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|---|
| Weibo | 80.3 | 80.3 | 80.9 | 81.0 | 93.3 | 94.7 | 94.8 |
| Reddit | 44.9 | 44.9 | 45.1 | 45.7 | 49.1 | 51.9 | 59.1 |
| Amazon | 69.6 | 70.7 | 75.9 | 89.0 | 93.3 | 95.6 | 96.4 |
| YelpChi | 46.2 | 52.1 | 64.6 | 73.6 | 78.5 | 82.3 | 83.4 |
| BlogCatalog | 57.8 | 57.8 | 57.8 | 57.8 | 57.8 | 58.2 | 61.2 |
| Facebook | 80.9 | 80.9 | 80.8 | 80.8 | 80.7 | 80.4 | 80.1 |
| ACM | 71.9 | 71.9 | 71.9 | 71.9 | 80.7 | 85.7 | 87.2 |
| Tolokers | 46.0 | 49.1 | 58.0 | 70.8 | 73.4 | 74.2 | 74.9 |
| Questions | 53.8 | 53.9 | 54.2 | 54.8 | 59.2 | 66.1 | 70.3 |
| T-Finance | 83.3 | 84.7 | 86.1 | 88.3 | 92.6 | 93.2 | 93.6 |
| Elliptic | 67.3 | 85.1 | 89.6 | 92.0 | 94.1 | 95.1 | 95.7 |
| Elliptic++ | 66.5 | 86.5 | 89.9 | 92.1 | 94.2 | 95.1 | 95.6 |
| DGraph | 47.4 | 69.3 | 71.2 | 71.9 | 72.3 | 72.6 | 72.7 |

The node features help where they separate the anomalies by themselves. At 5% labels: Amazon 93.3 (69.8 without),
Tolokers 73.4 (63.9 without), T-Finance 92.6 (85.4 without), Elliptic 94.1 (87.6 without), DGraph 72.3 (66.2
without), Elliptic++ 94.2 (88.2 without). On the other graphs that column moves by less than three points, in
either direction: with two models on offer the test corrects for two comparisons, so it can also act a little
later (ACM 80.7 against 82.1). The mean gain rises from +10.9 to +15.7 at 5% and from +13.4 to +19.2 at 20%. Used
without the test, the same model is the worst reading of the table (last row above).

```bash
for d in weibo reddit amazon yelpchi blogcatalog facebook acm tolokers questions t_finance elliptic elliptic_plus_plus dgraph; do
  python run_ebgad.py --dataset $d --pca 64 --out results/label_free
done
PYTHONPATH=. python ebgad/experiments/label_fraction.py results/label_free --out rule.json
PYTHONPATH=. python ebgad/experiments/label_fraction.py results/label_free --features --out features.json
PYTHONPATH=. python ebgad/experiments/label_fraction.py results/label_free --alpha 0.5 --min-labeled 2 --out permissive.json
PYTHONPATH=. python ebgad/experiments/label_table.py rule.json --features features.json --permissive permissive.json
```

The outputs of these studies are in `docs/benchmarks/labels/`, and the last command rebuilds the tables from them.
The DGraph rows come from a separate call with 5 draws (`label_fraction.py results/label_free dgraph --draws 5`,
with the options of each study); the commands above draw 20 times there as well, which takes four times as long.

### Where the label-free selection is already strong

The same rule on the score pools of the paper's runs (the camera-ready dumps of the `neurips2026` tag, 225 to
235 scores per graph), where the default is the paper's label-free selection:

| Dataset | Label-free | the rule: 0.5% | 1% | 5% | 20% | no test: 0.5% | 1% | 5% | 20% |
|---|---|---|---|---|---|---|---|---|---|
| Weibo | 95.1 | 95.1 | 95.1 | 95.1 | 95.1 | 92.4 | 92.8 | 94.2 | 94.6 |
| Facebook | 91.4 | 91.4 | 91.4 | 91.3 | 90.9 | 90.7 | 88.0 | 86.1 | 87.2 |
| T-Finance | 84.8 | 84.9 | 85.4 | 89.8 | 92.6 | 85.7 | 88.7 | 90.7 | 92.6 |

Here the test matters most. Fitting on the labels without it loses up to 2.7 points on Weibo and 8.2 on
Facebook (at 10% labels, two labeled anomalies), because the label-free score is already at the top of the pool.
The rule keeps that score, and on T-Finance, where the labels do carry something new, it gains 5 points at 5%
labels and 7.8 at 20%. These pools need the tag's score dumps and are not reproduced by the commands above; the
study output is `docs/benchmarks/labels/paper_pools.json`.

## Choosing the evidence bar

The default (level 0.05, five labeled nodes per class) is for the case where you do not know how good the
label-free score is: it replaces that score wrongly with a probability of about the level of the test at most. If
you know the label-free selection is poor on your data, `--label-alpha 0.5 --label-min 2` switches as soon as the
model looks better on the labeled nodes; the "lower bar" row of the gain table shows what that buys and costs.

## Limits

- The test assumes the labeled nodes are a random sample of the nodes. Labels that come from an investigation
  queue are biased toward the cases that were easy to find, and a model fitted on them inherits that.
- A stacked score has no closed-form null distribution, unlike the members of the bank.
  `use_labels(..., members=True)` adds every member of the bank, read upward or downward, to the alternatives;
  a member keeps its null, at the price of a correction over many more candidates.
- The labels are used after the fit. The prior itself is still fitted on all nodes.
- What the labels repair is mostly the reading of the model, not the model: the gain is largest on the graphs
  where neither equilibrium score ranks the anomalies well without labels (`docs/selection.md`), and small where
  the label-free score is already good.

## Tests

`tests/test_labels.py` checks the AUROC components against their definitions, the paired variance against
DeLong's formula, that too few labels never override, that a poor or upside-down default is replaced once the
labels allow it, that a good default is kept, and the entry point.
