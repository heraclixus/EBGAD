# Benchmark runs

Result files of the runs behind the tables in `docs/selection.md`, `docs/weighted_graphs.md` and
`docs/partial_labels.md`. They were written by the code of this repository on Linux (Python 3.11); numbers move
in the second decimal between platforms, and the runs were spread over three machines. On one machine they
repeat: eight of the label-free runs were made again with another number of threads; five gave the same AUROC
and AUPRC for every score, and the other three differed by less than 0.001 points. Per-node scores are not
stored here: rerun the command to get `<dataset>_scores.npz`.

| Folder or file | Content | Command, for every dataset `NAME` |
|---|---|---|
| `label_free/` | the label-free run | `python run_ebgad.py --dataset NAME --pca 64` |
| `count_weights/` | the same with entry counts as edge weights | `... --edge-weights count` |
| `affinity_weights/` | the same with feature-affinity edge weights | `... --graph affinity`, with `--k full` on the five graphs of 8,000 to 20,000 nodes |
| `modes_fit/` | the five graphs above 20,000 nodes fitted on the computed modes only | `... --fit modes` |
| `full_spectrum/` | T-Finance and Questions with every eigenpair | `... --k full` |
| `edge_structure.json` | what the stored graphs hold | `python tools/edge_stats.py NAME` |
| `labels/rule.json` | the label-fraction study, default rule; holds the strict bar as well | `PYTHONPATH=. python ebgad/experiments/label_fraction.py RESULTS_DIR NAME ...`, on the folder of the label-free runs; 20 draws, and `--draws 5` for `dgraph` |
| `labels/features.json` | the same with the node features offered, and the plain forest | `... --features` |
| `labels/rule_field.json` | the default study with the label field, an option | `... --field` |
| `labels/features_field.json` | the study with the node features and the label field | `... --features --field` |
| `labels/paper_pools.json` | the rule on the score pools of the paper's runs (Weibo, Facebook, T-Finance) | needs the dumps of the `neurips2026` tag |

The datasets are those of the tables in `docs/` (see `DATA.md` for the files); `dgraph` is the full graph of 3.7
million nodes. `--pca 64` applies only to feature matrices wider than 64. A result file holds the fit, the AUROC
and AUPRC of every score of the bank, the selected score, the options of the run, and the modes it computed
(`modes_computed`), how many of them are nullspace (`null_modes`) and how many it models (`k`); `degenerate` is
true when every computed mode is nullspace. `fit` says whether the likelihood ran over the whole spectrum
(`whole`, the default when the spectrum is truncated) or over the computed modes (`modes`, which is the same sum
when all modes are computed), and `grid_bank` lists the scores of the bandwidths the likelihood did not choose.

The tables are rebuilt from these files:

```bash
PYTHONPATH=. python ebgad/experiments/benchmark_table.py docs/benchmarks/label_free \
    --compare docs/benchmarks/count_weights docs/benchmarks/affinity_weights
PYTHONPATH=. python ebgad/experiments/benchmark_table.py docs/benchmarks/modes_fit
PYTHONPATH=. python ebgad/experiments/label_table.py docs/benchmarks/labels/rule.json \
    --features docs/benchmarks/labels/features.json \
    --field docs/benchmarks/labels/rule_field.json --features-field docs/benchmarks/labels/features_field.json
```
