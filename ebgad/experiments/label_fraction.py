"""What do a few labels buy? The rule of ebgad/labels.py on score dumps, at several label fractions.

Usage: PYTHONPATH=. python ebgad/experiments/label_fraction.py RESULTS_DIR [dataset ...]
       [--fracs 0.005,0.01,0.02,0.05,0.1,0.2] [--draws 20] [--features] [--alpha 0.05] [--min-labeled 5]
       [--members] [--out FILE.json]

RESULTS_DIR holds the <dataset>.json and <dataset>_scores.npz files written by run_ebgad.py. For every fraction,
that share of the evaluable nodes is labeled at random (so the number of labeled anomalies varies, and can be 0),
the rule chooses a score, and everything is evaluated by AUROC on the remaining evaluable nodes, averaged over
the draws:

  free    the label-free selection, no labels used
  rule    ebgad.labels.use_labels: the label-free selection unless a candidate is significantly better
  select  the bank member and direction with the best AUROC on the labeled nodes, no guard
  stack   logistic regression on the ranks of the bank, no guard
  +feat   logistic regression on the bank and the node features, no guard (with --features)

"switch" is the share of draws in which the rule left the label-free selection. The defaults are those of
run_ebgad.py --label-frac, so "rule" is what the pipeline does with the same labels.
"""
import argparse
import glob
import json
import os

import numpy as np
from sklearn.metrics import roc_auc_score

from ebgad.labels import LABEL_MIN, reveal_labels, use_labels


def node_features(name, y_dump):
    """Processed node features in dataset order, or None when the dataset is not available or does not match."""
    try:
        from data_utils import load_data
        from ebgad.prep import preprocess_features
        data = load_data(name)
        if data.x.shape[0] != len(y_dump) or not np.array_equal(data.y.numpy() == 1, y_dump == 1):
            return None
        return preprocess_features(data.x, data.edge_index, pca=64 if data.x.shape[1] > 100 else None).numpy()
    except Exception as exc:
        print(f"  [{name}] features not used: {str(exc)[:80]}")
        return None


def study(results_dir, name, fracs, draws, with_features, alpha, min_labeled, members=False):
    z = np.load(os.path.join(results_dir, name + "_scores.npz"))
    with open(os.path.join(results_dir, name + ".json")) as fh:
        default = json.load(fh)["selected"]
    y = z["y"].astype(int)
    scores = {k: z[k] for k in z.files if k not in ("y", "labeled") and not k.startswith("LABELS")}
    features = node_features(name, y) if with_features else None
    evaluable = (y == 0) | (y == 1)
    auc = lambda s, test: 100.0 * roc_auc_score(y[test], np.nan_to_num(s[test]))
    rec = {"n": int(evaluable.sum()), "anomaly_rate": float(100 * (y[evaluable] == 1).mean()), "bank": len(scores),
           "default": default, "features": features is not None, "draws": draws, "fracs": {}}
    for p in fracs:
        cells = {k: [] for k in ("free", "rule", "select", "stack", "+feat", "n_anomalies", "switch")}
        choices = {}
        for draw in range(draws):
            labeled, y_lab = reveal_labels(y, p, seed=1000 * draw + 17)
            test = evaluable.copy()
            test[labeled] = False
            out = use_labels(scores, default, labeled, y_lab, features=features, alpha=alpha, min_labeled=min_labeled,
                             members=members)
            cells["n_anomalies"].append(out.n_anomalies)
            cells["switch"].append(float(out.switched))
            cells["free"].append(auc(scores[default], test))
            cells["rule"].append(auc(out.score, test))
            for key, tag in (("select", "select"), ("stack", "stack"), ("+feat", "stack+features")):
                cells[key].append(auc(out.extras[tag], test) if tag in out.extras else cells["free"][-1])
            if out.switched:
                choices[out.choice] = choices.get(out.choice, 0) + 1
        rec["fracs"][str(p)] = {k: float(np.mean(v)) for k, v in cells.items()}
        rec["fracs"][str(p)]["choices"] = choices
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--fracs", default="0.005,0.01,0.02,0.05,0.1,0.2")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--features", action="store_true", help="add the node features to the stacked model (loads the datasets)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--min-labeled", type=int, default=LABEL_MIN)
    ap.add_argument("--members", action="store_true",
                    help="also offer every bank member, read upward or downward, as an alternative")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    fracs = [float(v) for v in args.fracs.split(",")]
    names = args.datasets or sorted(os.path.basename(f)[:-len("_scores.npz")]
                                    for f in glob.glob(os.path.join(args.results_dir, "*_scores.npz")))
    results = {}
    for name in names:
        rec = study(args.results_dir, name, fracs, args.draws, args.features, args.alpha, args.min_labeled,
                    args.members)
        results[name] = rec
        print("%-19s n=%-7d anomalies %4.1f%%  bank %d  label-free selection: %s%s" % (
            name, rec["n"], rec["anomaly_rate"], rec["bank"], rec["default"], "" if not args.features or rec["features"] else "  (no features)"))
        for p in fracs:
            c = rec["fracs"][str(p)]
            top = max(c["choices"], key=c["choices"].get) if c["choices"] else "-"
            print("   %5.1f%% labels (%6.1f anomalies)  free %5.1f  rule %5.1f  | select %5.1f  stack %5.1f%s | switch %3.0f%% -> %s" % (
                100 * p, c["n_anomalies"], c["free"], c["rule"], c["select"], c["stack"],
                "  +feat %5.1f" % c["+feat"] if rec["features"] else "", 100 * c["switch"], top), flush=True)
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
