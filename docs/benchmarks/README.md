# Benchmark runs

Result files of the runs behind the tables in `docs/selection.md`, `docs/weighted_graphs.md` and
`docs/partial_labels.md`. They were written by the code of this repository on Linux (Python 3.11); numbers move
in the second decimal between platforms. On one platform they repeat: eight of these runs were made again with
another number of threads; six gave the same AUROC and AUPRC for every score, and the other two differed by less
than 0.001 points. Per-node scores are not stored here: rerun the command to get `<dataset>_scores.npz`.

| Folder or file | Content | Command, for every dataset `NAME` |
|---|---|---|
| `label_free/` | the label-free run | `python run_ebgad.py --dataset NAME --pca 64` |
| `count_weights/` | the same with entry counts as edge weights | `... --edge-weights count` |
| `affinity_weights/` | the same with feature-affinity edge weights | `... --graph affinity`, with `--k full` on the five graphs of 8,000 to 20,000 nodes |
| `edge_structure.json` | what the stored graphs hold | `python tools/edge_stats.py NAME` |
| `labels/rule.json` | the label-fraction study, default rule | `PYTHONPATH=. python ebgad/experiments/label_fraction.py RESULTS_DIR NAME ...`, on the folder of the label-free runs; 20 draws, and `--draws 5` for `dgraph` |
| `labels/features.json` | the same with the node features offered | `... --features` |
| `labels/permissive.json` | the same with a lower evidence bar | `... --alpha 0.5 --min-labeled 2` |
| `labels/paper_pools.json` | the rule on the score pools of the paper's runs | needs the dumps of the `neurips2026` tag |

The datasets are those of the tables in `docs/` (see `DATA.md` for the files); `dgraph` is the full graph of 3.7
million nodes. `--pca 64` applies only to feature matrices wider than 64. A result file holds the fit, the AUROC
and AUPRC of every score of the bank, the selected score, the options of the run, and the modes it computed
(`modes_computed`), how many of them are nullspace (`null_modes`) and how many it models (`k`); `degenerate` is
true when every computed mode is nullspace.

The tables are rebuilt from these files:

```bash
PYTHONPATH=. python ebgad/experiments/benchmark_table.py docs/benchmarks/label_free \
    --compare docs/benchmarks/count_weights docs/benchmarks/affinity_weights
PYTHONPATH=. python ebgad/experiments/label_table.py docs/benchmarks/labels/rule.json \
    --features docs/benchmarks/labels/features.json --permissive docs/benchmarks/labels/permissive.json
```
