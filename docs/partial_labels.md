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

AUROC (%) on the nodes that were not labeled, mean of 20 random draws of the labeled nodes. The labeled share is
drawn at random, so at 1% a graph with 4% anomalies has about four labeled anomalies per 10,000 nodes.

### The package's own bank

Label-free runs with the default options (`--pca 64` for feature matrices wider than 100), then
`ebgad/experiments/label_fraction.py` on the score dumps:

| Dataset | Label-free | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|---|
| Weibo | 69.0 | 68.9 | 68.9 | 68.9 | 85.5 | 94.5 | 94.5 |
| Reddit | 44.2 | 44.3 | 44.3 | 44.3 | 44.2 | 44.0 | 45.4 |
| Amazon | 43.6 | 43.5 | 43.5 | 51.8 | 64.7 | 73.3 | 75.6 |
| YelpChi | 37.0 | 37.0 | 46.6 | 65.3 | 73.2 | 73.3 | 73.5 |
| BlogCatalog | 44.6 | 44.6 | 44.7 | 44.6 | 45.8 | 47.5 | 54.1 |
| Facebook | 21.2 | 21.2 | 21.2 | 21.2 | 21.2 | 21.5 | 21.3 |
| ACM | 68.4 | 68.4 | 68.4 | 68.4 | 70.9 | 84.6 | 87.1 |
| Tolokers | 49.0 | 49.1 | 49.1 | 49.1 | 55.9 | 66.1 | 67.2 |
| Questions | 58.8 | 58.7 | 58.8 | 58.7 | 58.8 | 61.3 | 66.8 |

Gain over the label-free selection, mean over the nine datasets, with the worst dataset in brackets:

| Reading | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|
| the rule | +0.0 [0.0] | +1.1 [0.0] | +4.1 [0.0] | +9.4 [0.0] | +14.5 [0.0] | +16.8 [0.0] |
| the rule with `--label-features` | +0.0 [0.0] | +1.7 [0.0] | +8.2 [0.0] | +15.3 [0.0] | +19.3 [0.0] | +22.2 [0.0] |
| `--label-alpha 0.5 --label-min 2` | +1.3 [0.0] | +3.5 [-0.5] | +6.0 [0.0] | +12.9 [0.0] | +17.4 [+1.9] | +21.5 [+4.6] |
| stack, no test | +10.5 [+1.4] | +14.5 [+3.3] | +17.6 [+4.8] | +21.7 [+6.7] | +24.8 [+7.5] | +26.1 [+8.1] |
| stack+features, no test | +10.1 [-20.0] | +12.2 [-19.2] | +13.3 [-17.4] | +17.4 [-11.7] | +22.0 [-3.0] | +25.0 [+5.6] |

The rule never loses, and its gain grows with the labels. It leaves a lot on the table at 0.5% to 2%: on this
bank the label-free selection is weak (below 50 on six of the nine graphs, which means the selected score ranks
the wrong way), so a model fitted on two or three labeled anomalies already beats it, but two or three anomalies are not
evidence the test can act on. Facebook has 25 anomalies in all and never reaches five labeled ones.

The node features help where they separate the anomalies by themselves: with `--label-features` Amazon reaches
94.6 at 5% labels (64.7 without), YelpChi 78.3 (73.2) and Tolokers 73.4 (55.9). Used without the test they cost
up to 20 points on other graphs, which the rule avoids.

```bash
for d in weibo blogcatalog facebook acm questions; do python run_ebgad.py --dataset $d --pca 64 --out results/bank; done
for d in reddit amazon yelpchi tolokers; do python run_ebgad.py --dataset $d --out results/bank; done
PYTHONPATH=. python ebgad/experiments/label_fraction.py results/bank [--features] [--alpha 0.5 --min-labeled 2]
```

### Where the label-free selection is already strong

The same rule on the score pools of the paper's runs (the camera-ready dumps of the `neurips2026` tag, 225 to
235 scores per graph), where the default is the paper's label-free selection:

| Dataset | Label-free | the rule: 0.5% | 1% | 5% | 20% | no test: 0.5% | 1% | 5% | 20% |
|---|---|---|---|---|---|---|---|---|---|
| Weibo | 95.1 | 95.1 | 95.1 | 95.1 | 95.1 | 92.4 | 92.8 | 94.2 | 94.6 |
| Facebook | 91.4 | 91.4 | 91.4 | 91.3 | 90.9 | 90.7 | 88.0 | 86.1 | 87.2 |
| T-Finance | 84.8 | 84.9 | 85.4 | 89.8 | 92.6 | 85.7 | 88.7 | 90.7 | 92.6 |

Here the test matters. Fitting on the labels without it loses up to 2.7 points on Weibo and 8.2 on Facebook
(at 10% labels, two labeled anomalies), because the label-free score is already at the top of the pool. The
rule keeps that score, and on T-Finance, where the labels do carry something new, it gains 5 points at 5%
labels and 7.8 at 20%. These pools need the tag's score dumps and are not reproduced by the commands above.

## Choosing the evidence bar

The default (level 0.05, five labeled nodes per class) is for the case where you do not know how good the
label-free score is: it replaces that score wrongly with a probability of about the level of the test at most. If you know the
label-free selection is poor on your data, `--label-alpha 0.5 --label-min 2` switches as soon as the model looks
better on the labeled nodes; the third row of the second table shows what that buys and costs.

## Limits

- The test assumes the labeled nodes are a random sample of the nodes. Labels that come from an investigation
  queue are biased toward the cases that were easy to find, and a model fitted on them inherits that.
- A stacked score has no closed-form null distribution, unlike the members of the bank.
  `use_labels(..., members=True)` adds every member of the bank, read upward or downward, to the alternatives;
  a member keeps its null, at the price of a correction over many more candidates.
- The labels are used after the fit. The prior itself is still fitted on all nodes.
- Much of the gain above repairs the label-free selection of this package's bank, which often picks a score
  that ranks the wrong way. That selection is the weakest part of the label-free pipeline.

## Tests

`tests/test_labels.py` checks the AUROC components against their definitions, the paired variance against
DeLong's formula, that too few labels never override, that a poor or upside-down default is replaced once the
labels allow it, that a good default is kept, and the entry point.
