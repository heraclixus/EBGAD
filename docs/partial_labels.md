# Using a few labels

The pipeline is label-free. In practice a small share of the nodes is often labeled: confirmed fraud cases,
accounts that were reviewed and cleared. `ebgad/labels.py` uses such labels without giving up the label-free
result when the labels are too few to say anything.

## The rule

The label-free run ends with a bank of scores and one selected score, the default. Given labeled nodes (1
anomaly, 0 normal):

1. A logistic regression on the ranks of the whole bank is fitted on the labeled nodes ("stack"). With
   `--label-features` two more models are fitted: the same regression with the node features added
   ("stack+features"), and a random forest on the ranks of the bank, the node features and their one- and
   two-hop neighbor means ("forest", scikit-learn's default settings). With `--label-field` every model also
   sees the label field (an option, next section).
2. Each model is scored on the labeled nodes by cross-validation, so on nodes it was not fitted on.
3. A model replaces the default when its AUROC on the labeled nodes is higher than the default's by a margin
   whose one-sided lower confidence bound, at the level `--label-alpha`, is positive. The bound uses the paired
   DeLong variance (both scores are evaluated on the same nodes) and a Student-t quantile, with a Bonferroni
   correction when several models are offered.
4. With fewer than five labeled anomalies, or five labeled normal nodes, the default is kept.

The level is 0.5 by default. With one model on offer the default is then replaced as soon as the out-of-fold
estimate is better; with three, the estimate has to be ahead by about one standard error. `--label-alpha 0.05`
is the strict bar, "override only on strong evidence". The model that wins is refitted on every labeled node and
scores all nodes.

## The label field, an option

Where anomalies sit together on the graph, the labels of a node's neighbors say something about the node. The
model has a form for that. The prior it puts on every feature is a prior for any field on the graph; if the
labels are taken as noisy observations of an anomaly field, the posterior mean of that field is the model's
template operator, gamma^2 (gamma^2 I + L)^-1, applied to the indicator of the labeled anomalies. With
`--label-field` the fitted models get twelve more columns: that field, the same for the labeled normal nodes,
and the share of the first in their sum, at the bandwidths 0.2, 0.5, 1 and 2, each as a rank over all nodes. The
graph is read as undirected and unweighted, as for the neighbor means.

A labeled node's own label never enters its own columns. The labeled nodes are split into the folds of step 2,
and a node of one fold gets the field of the labels of the other folds; an unlabeled node gets the field of all
labels. In the cross-validation of step 2 the columns of the training nodes leave out the held-out fold as well,
so the estimate that decides is out-of-fold in the columns too. The operator is linear: it is applied once per
fold and class (40 sparse solves), and every field needed is a sum.

The field is empty on every connected component that holds no labeled node. When the labels come from one part
of the graph and the nodes to be scored lie in another, the fitted models would learn columns that are empty
where they are applied, and the check of step 3 would not notice, because it validates on labeled nodes. The
field is therefore used only when the unlabeled nodes are reached by labels as the labeled ones are: the share
of unlabeled nodes in a component without any label may exceed the share of labeled nodes in a component without
a label of another fold by at most 0.1 (`ebgad.labels.label_reach`). Otherwise the field is left out, and the
run says so.

The field is off unless it is asked for. What it adds with labels that are a random sample of the nodes, and why
that is not enough to make it the default, is under "What the label field adds" below.

**As of each node.** With `--label-times FILE.npy`, a file with the period in which each node first appears, the
field of a node holds only the labels of nodes of earlier periods. For a node that appears after every labeled
node that is the field of all labels, as before. What changes is what the models are fitted on: a labeled node
no longer sees the labels of nodes of its own period or of later ones, so its row is built the way the row of a
later node will be, and a node's own label is never among the earlier ones. It is the form for labels that are
older than the nodes to be scored. The operator is applied once per bandwidth, fold, class and period of the
labeled nodes, so give periods (days, weeks, steps) and not raw timestamps; more than 256 distinct periods among
the labeled nodes are refused. A field that is empty on every node, because no label of an earlier period
reaches a later node, is left out.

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
| `--label-features` | also offer the two models that see the node features |
| `--label-field` | every fitted model also sees the label field (off by default) |
| `--label-times FILE.npy` | the label field as of each node: only the labels of nodes of earlier periods; switches the field on |
| `--label-alpha` | level of the bound a model has to clear: 0.5 by default, 0.05 for the strict bar |
| `--label-min` | labeled anomalies, and labeled normal nodes, needed before anything is replaced (5) |

In Python: `ebgad.labels.use_labels(scores, default, labeled, y_labeled, features=None, edge_index=None)`
returns the final score, the choice and its reason, the candidates with their bounds, and the unchecked
readings. Any columns can be passed as `features`; a directed graph's in- and out-degrees, for example.
`label_field=True` adds the label field (it needs `edge_index`), `node_times=` gives it as of each node,
`field_reach=None` drops its reach condition, and `ebgad.labels.LabelField` computes the columns.

## Measurements

AUROC (%) on the nodes that were not labeled, mean of 20 random draws of the labeled nodes (5 on DGraph, where
even the smallest share labels about 78 anomalies). The labeled share is drawn at random among the nodes that
have a label, so at 1% a graph with 4% anomalies has about four labeled anomalies per 10,000 nodes. Labeled
anomalies behind each cell of the tables below, mean over the draws:

| Dataset | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|
| Weibo | 1.4 | 3.4 | 7.0 | 17.8 | 35.0 | 72.1 |
| Reddit | 2.0 | 3.5 | 6.4 | 17.6 | 36.4 | 72.7 |
| Amazon | 3.4 | 6.6 | 12.9 | 34.2 | 67.0 | 138.2 |
| YelpChi | 5.4 | 11.3 | 22.5 | 58.4 | 120.2 | 240.6 |
| BlogCatalog | 1.8 | 3.2 | 6.3 | 15.2 | 31.4 | 61.5 |
| Facebook | 0.1 | 0.3 | 0.5 | 0.8 | 2.1 | 4.3 |
| ACM | 2.7 | 5.3 | 12.2 | 30.9 | 60.4 | 120.8 |
| Tolokers | 12.4 | 25.2 | 51.2 | 129.3 | 259.0 | 521.0 |
| Questions | 6.5 | 12.8 | 28.3 | 73.6 | 145.8 | 293.6 |
| T-Finance | 8.3 | 17.1 | 33.5 | 88.5 | 181.2 | 358.8 |
| Elliptic | 21.3 | 44.0 | 91.7 | 226.0 | 458.6 | 912.2 |
| Elliptic++ | 21.3 | 44.0 | 91.7 | 226.0 | 458.6 | 912.2 |
| DGraph | 78.4 | 152.4 | 309.6 | 778.0 | 1569.8 | 3087.4 |

### On the benchmarks

The label-free runs of `docs/selection.md` (one command for every dataset, selected score `EQ`), then
`ebgad/experiments/label_fraction.py` on their score dumps. The rule, at each share of labeled nodes:

| Dataset | Label-free | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|---|
| Weibo | 80.3 | 80.3 | 84.0 | 92.9 | 95.3 | 95.4 | 95.4 |
| Reddit | 44.9 | 45.5 | 46.7 | 52.9 | 56.4 | 59.6 | 61.9 |
| Amazon | 69.6 | 69.6 | 70.1 | 72.0 | 79.0 | 80.1 | 81.6 |
| YelpChi | 46.2 | 64.0 | 72.5 | 74.4 | 76.0 | 76.4 | 76.7 |
| BlogCatalog | 57.8 | 57.8 | 58.8 | 63.8 | 72.0 | 75.9 | 77.5 |
| Facebook | 80.9 | 80.9 | 80.8 | 80.8 | 80.7 | 80.4 | 85.2 |
| ACM | 71.9 | 72.5 | 76.9 | 83.8 | 89.3 | 90.5 | 91.3 |
| Tolokers | 46.0 | 52.9 | 58.9 | 65.6 | 68.3 | 69.4 | 70.4 |
| Questions | 54.0 | 56.4 | 59.3 | 60.8 | 64.7 | 66.2 | 66.8 |
| T-Finance | 84.9 | 85.5 | 86.1 | 87.5 | 88.9 | 89.4 | 89.9 |
| Elliptic | 67.3 | 86.5 | 87.0 | 87.5 | 87.8 | 87.9 | 88.0 |
| Elliptic++ | 66.5 | 87.2 | 87.7 | 88.1 | 88.3 | 88.4 | 88.4 |
| DGraph | 47.4 | 65.9 | 67.1 | 67.6 | 67.7 | 67.9 | 68.0 |
| **Mean** | 62.9 | 69.6 | 72.0 | 75.2 | 78.0 | 79.0 | 80.1 |

What the rule adds grows with the labels, and its mean over the draws is never below the label-free score, on
any graph at any share. It acts as soon as five anomalies are labeled: at 0.5%, Elliptic++ gains 20.7 points,
Elliptic gains 19.2 points, DGraph gains 18.5 points, YelpChi gains 17.8 points and Tolokers gains 6.9 points.
Facebook has so few anomalies that five of them are labeled only in some draws at 20% (4.3 on average): its row
moves there, and before that it drifts only because the held-out nodes change with the share. After 20% of the
labels the gain is still under five points on T-Finance: the scores of the bank hold little that the label-free
selection misses there, so labels can re-rank them but not add signal the scores lack (the node features can,
see below).

Gain over the label-free selection, mean over the thirteen datasets, with the worst dataset in brackets:

| Reading | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|
| the rule | +6.7 [+0.0] | +9.1 [+0.0] | +12.3 [+0.0] | +15.2 [+0.0] | +16.2 [+0.0] | +17.3 [+5.0] |
| the rule at the strict bar (alpha 0.05) | +4.8 [+0.0] | +6.5 [+0.0] | +9.9 [+0.0] | +13.6 [+0.0] | +15.5 [+0.0] | +16.8 [+3.3] |
| best member on the labeled nodes, no check | +7.3 [-8.0] | +9.3 [-1.1] | +11.3 [+1.1] | +12.4 [+1.5] | +13.2 [+1.8] | +13.4 [+2.0] |
| stack, no check | +8.9 [-5.1] | +11.5 [+0.7] | +14.0 [+2.1] | +15.9 [+4.1] | +16.7 [+4.6] | +17.6 [+5.0] |
| the rule with the label field | +7.4 [+0.0] | +9.7 [-1.2] | +13.5 [+0.0] | +17.7 [+0.0] | +20.0 [+0.0] | +22.5 [+6.7] |
| the rule with the node features | +7.7 [+0.0] | +11.7 [+0.0] | +15.6 [+0.0] | +19.6 [+0.0] | +21.1 [+0.0] | +22.9 [+6.2] |
| the rule with the node features at the strict bar | +5.6 [+0.0] | +8.9 [+0.0] | +12.8 [+0.0] | +18.2 [+0.0] | +20.6 [+0.0] | +22.5 [+2.4] |
| stack+features, no check | +8.3 [-22.9] | +9.4 [-21.6] | +10.2 [-18.8] | +12.3 [-18.2] | +14.6 [-19.5] | +17.0 [-15.8] |
| forest on bank, features and neighbor means, no check | +11.7 [-2.6] | +14.3 [+0.2] | +16.5 [+1.3] | +19.1 [+5.5] | +21.0 [+8.1] | +22.9 [+11.5] |
| plain forest on features and neighbor means, no check | +11.7 [-4.3] | +14.4 [-1.2] | +16.5 [+0.1] | +18.6 [+3.6] | +20.4 [+7.5] | +22.2 [+10.4] |
| the rule with the node features and the label field | +8.1 [+0.0] | +12.3 [+0.0] | +16.4 [+0.0] | +20.7 [+0.0] | +22.8 [+0.0] | +25.7 [+8.6] |
| the rule with the node features and the label field at the strict bar | +5.6 [+0.0] | +9.2 [+0.0] | +13.5 [+0.0] | +19.4 [+0.0] | +22.3 [+0.0] | +25.4 [+6.7] |
| forest on bank, features, neighbor means and label field, no check | +12.0 [-2.5] | +14.9 [+0.7] | +17.5 [+1.2] | +20.8 [+5.6] | +23.2 [+9.8] | +25.4 [+12.1] |

Reading the first rows: the default bar is ahead of the strict one by +1.9, +2.6, +2.5, +1.5, +0.7, +0.5 points
at the six shares, and the difference is largest where few anomalies are labeled, because a 5% test cannot pass
with a handful of them whatever its form. At the strict bar its mean over the draws is never below the
label-free score, on any graph at any share. Without any check the stacked model is a little better still on
average and worse on single graphs: its worst case is -5.1 points (Amazon at 0.5%), and that of the best member
chosen on the labeled nodes -8.0 (Amazon at 0.5%).

### With the node features

With `--label-features` the rule is offered two more models, a logistic regression on the bank and the node
features and a random forest on the bank, the features and their one- and two-hop neighbor means. Each cell
below holds two numbers. The first is the rule. The second is a plain supervised baseline on the same labeled
nodes that uses nothing of this package: a random forest with scikit-learn's default settings on the node
features and their neighbor means, used without any check.

| Dataset | Label-free | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|---|
| Weibo | 80.3 | 80.3 / 87.6 | 82.4 / 90.8 | 92.1 / 93.6 | 95.0 / 94.4 | 95.4 / 95.0 | 95.3 / 95.3 |
| Reddit | 44.9 | 45.2 / 52.0 | 45.9 / 53.5 | 50.4 / 54.7 | 55.2 / 57.1 | 58.1 / 59.2 | 63.0 / 61.7 |
| Amazon | 69.6 | 73.7 / 84.9 | 87.8 / 90.0 | 91.9 / 92.3 | 94.3 / 94.3 | 95.3 / 95.3 | 96.2 / 95.9 |
| YelpChi | 46.2 | 62.9 / 74.9 | 74.2 / 77.4 | 77.3 / 80.2 | 83.0 / 84.1 | 86.5 / 86.5 | 88.8 / 88.6 |
| BlogCatalog | 57.8 | 57.8 / 65.3 | 58.5 / 68.7 | 63.1 / 73.0 | 73.6 / 74.4 | 76.3 / 76.0 | 77.5 / 77.4 |
| Facebook | 80.9 | 80.9 / 80.5 | 80.8 / 81.1 | 80.8 / 82.6 | 80.7 / 84.3 | 80.4 / 87.9 | 86.2 / 90.5 |
| ACM | 71.9 | 71.9 / 67.5 | 73.2 / 70.7 | 82.9 / 72.0 | 89.3 / 76.0 | 90.5 / 80.3 | 91.3 / 87.4 |
| Tolokers | 46.0 | 58.5 / 69.1 | 66.7 / 72.2 | 73.4 / 75.8 | 78.3 / 79.3 | 80.5 / 81.0 | 82.3 / 82.5 |
| Questions | 54.0 | 54.3 / 56.4 | 56.0 / 57.4 | 58.4 / 59.9 | 65.5 / 62.9 | 67.9 / 64.9 | 70.7 / 66.9 |
| T-Finance | 84.9 | 88.4 / 93.6 | 92.3 / 94.4 | 93.3 / 94.7 | 95.3 / 95.2 | 95.9 / 95.6 | 96.4 / 96.0 |
| Elliptic | 67.3 | 87.6 / 86.8 | 90.0 / 91.4 | 91.9 / 93.7 | 94.2 / 95.2 | 95.5 / 96.0 | 96.6 / 96.9 |
| Elliptic++ | 66.5 | 87.9 / 87.9 | 90.4 / 91.6 | 92.6 / 93.9 | 94.6 / 95.3 | 95.9 / 96.3 | 96.9 / 97.1 |
| DGraph | 47.4 | 68.7 / 63.1 | 71.2 / 64.9 | 72.0 / 65.8 | 72.4 / 66.9 | 72.8 / 67.8 | 72.9 / 68.3 |
| **Mean** | 62.9 | 70.6 / 74.6 | 74.6 / 77.2 | 78.5 / 79.4 | 82.4 / 81.5 | 83.9 / 83.2 | 85.7 / 85.0 |

The node features help where they separate the anomalies by themselves. At 5% labels the rule gains three points
or more over the rule without features on Amazon (94.3 against 79.0), Tolokers (78.3 against 68.3), YelpChi
(83.0 against 76.0), T-Finance (95.3 against 88.9), Elliptic (94.2 against 87.8), Elliptic++ (94.6 against 88.3)
and DGraph (72.4 against 67.7); it is more than a point lower on Reddit (55.2 against 56.4), where three models
on offer make the correction for several comparisons harder to clear. The mean gain over the label-free score
rises from +15.2 to +19.6 at 5% labels and from +17.3 to +22.9 at 20%.

**Against the plain forest.** With node features and labels, a forest on the features and their neighbor means
is a strong detector by itself, and the comparison has to be stated plainly. Averaged over the thirteen graphs
the rule minus the plain forest is -4.0, -2.7, -0.9, +0.9, +0.7, +0.7 points at 0.5%, 1%, 2%, 5%, 10%, 20%
labels. From 5% labels on the rule is level with the plain forest or slightly ahead. Below that the plain forest
is ahead, because the rule waits for five labeled anomalies and for an out-of-fold estimate that beats the
label-free score, and the forest does not wait. What the rule gives in exchange is that it does not fall below
the label-free score: its mean over the draws is never below the label-free score, on any graph at any share;
the plain forest's mean is below it on ACM at 0.5% (-4.3); ACM at 1% (-1.2); Facebook at 0.5% (-0.3). At 5%
labels the rule is two points or more ahead of the plain forest on ACM (+13.3), DGraph (+5.6) and Questions
(+2.6) and two or more behind on Facebook (-3.6). The scores of the bank add little once the features and the
labels are in a forest together: the forest that also sees the bank is +0.0, -0.1, -0.0, +0.5, +0.6, +0.7 points
from the plain one at the six shares. So with node features and labels the label-free scores are a safe starting
point and a small addition; they are not where the accuracy comes from. Where there are no labels, or no
features worth the name, they are all there is.

### What the label field adds

The same two studies with `--field`, on the same draws. The rule with the label field minus the rule without
it, first without node features, then with them:

| Dataset | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|
| Weibo | +0.0 | +0.1 | +0.3 | +0.3 | +0.4 | +0.4 |
| Reddit | -0.3 | -0.8 | -1.6 | +2.5 | +3.5 | +5.5 |
| Amazon | +0.0 | -1.8 | -0.9 | -2.2 | -0.2 | -0.1 |
| YelpChi | +0.0 | +0.2 | +0.7 | +3.1 | +6.0 | +10.5 |
| BlogCatalog | +0.0 | +0.0 | +0.2 | +3.7 | +7.6 | +11.5 |
| Facebook | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +1.6 |
| ACM | +0.0 | -1.3 | +2.4 | +3.8 | +4.5 | +4.7 |
| Tolokers | +7.3 | +8.1 | +5.7 | +5.9 | +6.3 | +6.7 |
| Questions | +0.0 | -0.1 | +0.6 | +2.5 | +4.0 | +5.4 |
| T-Finance | +2.9 | +2.8 | +3.2 | +3.6 | +4.0 | +4.4 |
| Elliptic | +0.2 | +0.7 | +2.3 | +4.7 | +6.4 | +7.7 |
| Elliptic++ | +0.1 | +0.6 | +2.1 | +4.4 | +6.1 | +7.4 |
| DGraph | -1.3 | -0.6 | +0.0 | +0.7 | +1.4 | +2.2 |
| **Mean** | +0.7 | +0.6 | +1.1 | +2.5 | +3.8 | +5.2 |

| Dataset | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|
| Weibo | +0.0 | +0.8 | +0.8 | +0.4 | +0.1 | +0.3 |
| Reddit | +0.0 | +0.8 | -0.5 | +1.8 | +1.9 | +3.1 |
| Amazon | -0.1 | -0.5 | -0.1 | -0.2 | -0.1 | -0.1 |
| YelpChi | -0.3 | +0.3 | +0.6 | +0.8 | +0.6 | +1.7 |
| BlogCatalog | +0.0 | -0.7 | +1.3 | +3.1 | +9.0 | +15.1 |
| Facebook | +0.0 | +0.0 | +0.0 | +0.0 | +0.0 | +2.4 |
| ACM | +0.0 | +0.2 | +2.2 | +2.9 | +4.1 | +5.9 |
| Tolokers | +2.4 | +3.1 | +0.8 | +0.2 | +0.3 | +0.3 |
| Questions | +1.8 | +2.3 | +3.1 | +2.0 | +2.4 | +2.8 |
| T-Finance | +1.5 | +1.3 | +0.7 | +0.6 | +0.6 | +0.5 |
| Elliptic | +0.0 | +0.2 | +0.6 | +1.3 | +1.5 | +1.3 |
| Elliptic++ | +0.0 | +0.4 | +0.5 | +1.0 | +1.2 | +1.2 |
| DGraph | -0.8 | -0.5 | +0.0 | +0.5 | +1.0 | +1.6 |
| **Mean** | +0.3 | +0.6 | +0.8 | +1.1 | +1.7 | +2.8 |

Without node features the field adds +0.7, +0.6, +1.1, +2.5, +3.8, +5.2 points to the rule at the six shares,
five points or more at 20% labels on BlogCatalog, YelpChi, Elliptic, Elliptic++, Tolokers, Reddit and Questions.
It is less safe there: the rule with it is below the label-free score in one of the 78 cells (Amazon at 1%,
-1.2), and it is a point or more under the rule without it in five (Amazon at 1% and 5%, Reddit at 2%, ACM at
1%, DGraph at 0.5%).

With the node features it adds +0.3, +0.6, +0.8, +1.1, +1.7, +2.8 points, the rule with it is ahead by a tenth
of a point or more on 3, 9, 9, 11, 11, 12 of the thirteen graphs, and it costs a point or more in no cell. The
largest gains are on the two graphs with planted anomalies, BlogCatalog and ACM, where the anomalies are cliques
and a neighbor's label says a lot by construction; they carry a good part of the mean. With the field the rule
minus the plain forest is -3.6, -2.1, -0.2, +2.0, +2.4, +3.5 points at the six shares (without it: -4.0, -2.7,
-0.9, +0.9, +0.7, +0.7), and the forest that sees the bank and the field is +0.3, +0.5, +1.0, +2.1, +2.8, +3.2
from the plain one. So once the features and the labels are in a forest together, most of what this package
adds to it is the labels read on the graph. The plain forest was not given those columns, and nothing here says
it would gain less from them.

**Why it is not the default.** Every draw on this page labels a random sample of the nodes, so a node to be
scored has labeled nodes of its own neighborhood and of its own time around it. Labels in use are mostly older
than the nodes to be scored. We checked that on three graphs whose nodes carry a time: the labels come from the
nodes that appear up to some period, the scores are for nodes that first appear later, and the graph and the
features are those of the end. On DGraph the field kept its gain (+0.9 points of AUROC at 20% of the earlier
labels, as with random labels). On Elliptic no edge joins two time steps, and the reach condition left the field
out. On the address graph of Elliptic++ (wallet addresses as nodes; not among the datasets of this page) the
labels do reach the later nodes, and the rule with the field ended 2 to 5 points of AUROC and 14 to 22 of
average precision under the rule without it when every earlier label was used, and 7 to 8 of average precision
already with a fifth of them. The cross-validation showed no loss there, because every node it validates on is
from the earlier period. A gain that depends on how the labels were collected is something to ask for, not a
default: switch the field on when the labeled nodes are spread over the graph, and over time, like the nodes to
be scored.

These time-ordered checks are not reproduced by the commands of this page. Their protocol, the address graph
and what the labels of these graphs measure belong to a benchmark for financial risk on networks that is under
development in its own repository,
[financial-network-benchmark](https://github.com/heraclixus/financial-network-benchmark). It also rebuilds the
address features as they stood at each time step, which the checks here do not: here only the labels are late.

**With node times.** The field as of each node (`--label-times`) was then tried on the two graphs where labels
reach the later nodes, on nodes that none of the checks above had scored, with the bounds it had to meet written
down first. On the address graph, where the plain field had lost, the rule with it was ahead of both the rule
with the plain field and the rule without a field at every share of the earlier labels: by 2 to 4 points of
AUROC and 10 to 13 of average precision at 5% and 20% of them, under either of two ways of labeling the
addresses. On DGraph, where the plain field had kept its gain, it ended 0.4 to 0.5 points of AUROC under the
plain field, level with the rule without a field at 5% of the labels and above it at 20%. With labels that were
a random sample after all it stayed, from 5% of them on, level with or above the rule without a field and at
most half a point under the plain field. With few labels it missed its bound on DGraph: with about 80 labeled
anomalies, in time order, it ended 1.6 points of AUROC under the rule without a field (on the address graph it
was ahead with 35), and from about 400 it was within half a point. Two graphs: an option for labels that are
older than the nodes to be scored, to be used with some hundreds of labeled anomalies or more, not a default.

### How often the rule ends below the label-free score

The tables above are means over the draws. Share of single draws in which the rule ended more than one AUROC
point under the label-free score, over the thirteen graphs:

| Rule | 0.5% | 1% | 2% | 5% | 10% | 20% |
|---|---|---|---|---|---|---|
| the rule | 0.8% | 0.4% | 0.0% | 0.0% | 0.0% | 0.0% |
| at the strict bar | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| with the node features | 0.4% | 0.4% | 0.0% | 0.0% | 0.0% | 0.0% |
| with the node features, at the strict bar | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |
| with the label field | 0.4% | 1.2% | 0.0% | 0.0% | 0.0% | 0.0% |
| with the node features and the label field | 0.4% | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

Pooled over graphs and shares that is 0.2% of the draws at the default bar and 0.0% at the strict one (0.1% and
0.0% with the node features; with the label field 0.3% without the node features and 0.1% with them). "Not
below the label-free score" is a statement about these draws and about averages: a single draw can lose, and
another set of draws moves the means by a few tenths.

```bash
for d in weibo reddit amazon yelpchi blogcatalog facebook acm tolokers questions t_finance elliptic elliptic_plus_plus dgraph; do
  python run_ebgad.py --dataset $d --pca 64 --out results/label_free
done
PYTHONPATH=. python ebgad/experiments/label_fraction.py results/label_free --out rule.json
PYTHONPATH=. python ebgad/experiments/label_fraction.py results/label_free --features --out features.json
PYTHONPATH=. python ebgad/experiments/label_fraction.py results/label_free --field --out rule_field.json
PYTHONPATH=. python ebgad/experiments/label_fraction.py results/label_free --features --field --out features_field.json
PYTHONPATH=. python ebgad/experiments/label_table.py rule.json --features features.json \
    --field rule_field.json --features-field features_field.json
```

The outputs of these studies are in `docs/benchmarks/labels/`, and the last command rebuilds the tables from
them. Each study holds the rule at both bars, decided on the same fitted models. The DGraph rows come from a
separate call with 5 draws (`label_fraction.py results/label_free dgraph --draws 5`, with the options of each
study); the commands above draw 20 times there as well, which takes four times as long.

### Where the label-free selection is already strong

The same rule on the score pools of the paper's runs (the camera-ready dumps of the `neurips2026` tag, 225 to
235 scores per graph), where the default is the paper's label-free selection. Three groups of four columns: the
rule, the rule at the strict bar, and the stacked model without a check, each at 0.5%, 1%, 5% and 20% labels.
The label-free column is on all nodes; on the nodes held out at 20% it is 90.9 on Facebook, so that row drifts
for that reason and not because of the rule.

| Dataset | Label-free | the rule: 0.5% | 1% | 5% | 20% | strict: 0.5% | 1% | 5% | 20% | no check: 0.5% | 1% | 5% | 20% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Weibo | 95.1 | 95.1 | 95.1 | 95.0 | 94.9 | 95.1 | 95.1 | 95.1 | 95.1 | 92.4 | 92.8 | 94.2 | 94.6 |
| Facebook | 91.4 | 91.4 | 91.4 | 91.3 | 90.9 | 91.4 | 91.4 | 91.3 | 90.9 | 90.7 | 88.0 | 86.1 | 87.2 |
| T-Finance | 84.8 | 86.3 | 87.3 | 90.7 | 92.6 | 84.9 | 85.4 | 89.8 | 92.6 | 85.7 | 88.7 | 90.7 | 92.6 |

Here a check matters most. Fitting on the labels without one loses up to 8.1 points (Facebook at 10%), because
the label-free score is already at the top of the pool. At the default bar the rule is at most 0.2 points under
the label-free score (Weibo at 2%), and in its worst cell 10% of the draws are more than a point under it (Weibo
at 5%); at the strict bar those numbers are 0.1 and 5%. On T-Finance, where the labels do carry something new,
the default bar gains 1.6 points at 0.5% labels and 6.0 at 5% where the strict one gains 0.2 and 5.1. These
pools need the tag's score dumps and are not reproduced by the commands above; the study output is
`docs/benchmarks/labels/paper_pools.json`.

## Choosing the evidence bar

The default (level 0.5, five labeled nodes per class) uses the labels as soon as a cross-validated estimate says
they help. On the benchmark graphs it is where the labels buy most at small budgets, and the price is the one
measured above: a draw in which the rule ends more than a point under the label-free score happened in at most
0.8% of the draws at any label share, and where the label-free score is already excellent the rule can sit a few
tenths under it, with up to 10% of the draws more than a point below. The strict bar (`--label-alpha 0.05`) is
for the case where a replacement has to be defensible on its own: it replaces the label-free score wrongly with
a probability of about the level of the test, and it uses the labels later. `--label-min` lowers or raises the
number of labeled nodes per class below which nothing happens.

## Limits

- The rule assumes the labeled nodes are a random sample of the nodes. Labels that come from an investigation
  queue are biased toward the cases that were easy to find, and a model fitted on them inherits that.
- Every measurement on this page labels a random sample. With labels from an earlier period than the nodes to
  be scored, the readings that learn from the labels can end well below these tables (how far depends on the
  graph), and the label field can cost (see "What the label field adds"). Its reach condition catches only the
  extreme case, when no label reaches the nodes to be scored at all.
- A fitted score has no closed-form null distribution, unlike the members of the bank. `use_labels(...,
  members=True)` adds every member of the bank, read upward or downward, to the alternatives; a member keeps its
  null, at the price of a correction over many more candidates.
- The labels are used after the fit. The prior itself is still fitted on all nodes.
- Without node features, what the labels repair is the reading of the model, not the model: the gain is largest
  on the graphs where neither equilibrium score ranks the anomalies well without labels (`docs/selection.md`),
  and small where the label-free score is already good.
- With node features and enough labels, a supervised model on the features does not need the scores (the table
  above). The rule is then a way to get there without falling below the label-free result on the way.

## Tests

`tests/test_labels.py` checks the AUROC components against their definitions, the paired variance against
DeLong's formula, that too few labels never override, that a poor or upside-down default is replaced once the
labels allow it, that the strict bar keeps a good default and the default bar follows the out-of-fold estimate,
the neighbor means, the forest candidate, the label field (it is the template of the labels, a node's own label
never enters its columns, the out-of-fold fits train on rows that leave out the held-out fold, it is off unless
asked for, and it is left out when the labels do not reach the unlabeled nodes), its form as of each node (a
node's columns hold only the labels of earlier periods, the out-of-fold fits predict from rows that leave out the
node's own fold, an empty field is left out, raw timestamps are refused), and the entry point.