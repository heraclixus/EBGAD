"""What do a few labels buy? The rule of ebgad/labels.py on score dumps, at several label fractions.

Usage: PYTHONPATH=. python ebgad/experiments/label_fraction.py RESULTS_DIR [dataset ...]
       [--fracs 0.005,0.01,0.02,0.05,0.1,0.2] [--draws 20] [--features] [--field] [--alpha 0.5]
       [--min-labeled 5] [--graphs DIR] [--members] [--jobs N] [--out FILE.json]

RESULTS_DIR holds the <dataset>.json and <dataset>_scores.npz files written by run_ebgad.py. For every fraction,
that share of the evaluable nodes is labeled at random (so the number of labeled anomalies varies, and can be 0),
the rule chooses a score, and everything is evaluated by AUROC on the remaining evaluable nodes, averaged over
the draws:

  free    the label-free selection, no labels used
  rule    ebgad.labels.use_labels: the label-free selection unless a fitted model clears the bar on the labeled nodes
  strict  the same rule at the strict bar, alpha = 0.05, decided on the same fitted models
  select  the bank member and direction with the best AUROC on the labeled nodes, no check
  stack   logistic regression on the ranks of the bank, no check
  +feat   logistic regression on the bank and the node features, no check (with --features)
  forest  random forest on the bank, the node features and their neighbor means, no check (with --features)
  plain   random forest on the node features and their neighbor means alone, no check (with --features): a
          supervised baseline that uses nothing of this package

With --field every fitted model of the rule (stack, +feat, forest) also sees the label field of ebgad/labels.py,
as with run_ebgad.py --label-field; without --features the datasets are then loaded for their edges. The plain
forest never sees it.

"switch" is the share of draws in which the rule left the label-free selection, and "below" the share of draws
in which the rule ended more than one AUROC point under the label-free selection ("switch_strict" and
"below_strict" for the strict bar). The defaults are those of run_ebgad.py --label-frac, so "rule" is what the
pipeline does with the same labels.
"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import t as student_t
from sklearn.metrics import roc_auc_score

from ebgad.labels import LABEL_ALPHA, LABEL_MIN, _forest_proba, neighbor_means, reveal_labels, use_labels


STRICT_ALPHA = 0.05


def rule_at(out, alpha, default_vec):
    """The decision of ``use_labels`` at another level, from the candidates it already fitted: (score, switched)."""
    cands = [c for c in out.candidates if c.name in out.extras]
    if not cands or len(cands) != len(out.candidates):
        return default_vec, False
    critical = student_t.ppf(1.0 - alpha / len(cands), df=min(out.n_anomalies, out.n_normal) - 1)
    best = max(cands, key=lambda c: c.delta - critical * c.se)
    if best.delta - critical * best.se > 0:
        return out.extras[best.name], True
    return default_vec, False


def node_features(name, y_dump, graphs=None):
    """(processed node features in dataset order, edges), or (None, None) when the dataset is not available or does not match.

    ``name`` is a dataset name, or the stem of a graph file ``<graphs>/<name>.npz``.
    """
    try:
        from data_utils import load_data
        from ebgad.prep import preprocess_features
        path = os.path.join(graphs, name + ".npz") if graphs else None
        data = load_data(path if path and os.path.exists(path) else name)
        if data.x.shape[0] != len(y_dump) or not np.array_equal(data.y.numpy() == 1, y_dump == 1):
            return None, None
        x = preprocess_features(data.x, data.edge_index, pca=64 if data.x.shape[1] > 100 else None).numpy()
        return x.astype(np.float64), data.edge_index.numpy()
    except Exception as exc:
        print(f"  [{name}] features not used: {str(exc)[:80]}")
        return None, None


def study(results_dir, name, fracs, draws, with_features, alpha, min_labeled, members=False, jobs=None, seed_offset=17,
          graphs=None, label_field=False):
    z = np.load(os.path.join(results_dir, name + "_scores.npz"))
    with open(os.path.join(results_dir, name + ".json")) as fh:
        default = json.load(fh)["selected"]
    y = z["y"].astype(int)
    scores = {k: z[k] for k in z.files if k not in ("y", "labeled") and not k.startswith("LABELS")}
    features, edge_index = node_features(name, y, graphs) if with_features or label_field else (None, None)
    if not with_features:
        features = None                                    # only the edges are used, for the label field
    plain_design = np.column_stack([features, neighbor_means(features, edge_index)]) if features is not None else None
    evaluable = (y == 0) | (y == 1)
    held_all = np.where(evaluable)[0]
    auc = lambda s, test: 100.0 * roc_auc_score(y[test], np.nan_to_num(s[test]))
    rec = {"n": int(evaluable.sum()), "anomaly_rate": float(100 * (y[evaluable] == 1).mean()), "bank": len(scores),
           "default": default, "features": features is not None, "draws": draws, "alpha": alpha,
           "min_labeled": min_labeled, "seed_offset": seed_offset, **({"label_field": False} if label_field else {}),
           "fracs": {}}
    for p in fracs:
        cells = {k: [] for k in ("free", "rule", "strict", "select", "stack", "+feat", "forest", "plain", "n_anomalies",
                                 "switch", "switch_strict")}
        choices = {}
        for draw in range(draws):
            labeled, y_lab = reveal_labels(y, p, seed=1000 * draw + seed_offset)
            test = evaluable.copy()
            test[labeled] = False
            out = use_labels(scores, default, labeled, y_lab, features=features, edge_index=edge_index, alpha=alpha,
                             min_labeled=min_labeled, members=members, n_jobs=jobs, label_field=label_field)
            if out.label_field:
                rec["label_field"] = True                   # the fitted models saw the label field (key absent without --field)
            cells["n_anomalies"].append(out.n_anomalies)
            cells["switch"].append(float(out.switched))
            cells["free"].append(auc(scores[default], test))
            cells["rule"].append(auc(out.score, test))
            strict_vec, strict_switched = rule_at(out, STRICT_ALPHA, scores[default])
            cells["strict"].append(auc(strict_vec, test))
            cells["switch_strict"].append(float(strict_switched))
            for key, tag in (("select", "select"), ("stack", "stack"), ("+feat", "stack+features"), ("forest", "forest")):
                cells[key].append(auc(out.extras[tag], test) if tag in out.extras else cells["free"][-1])
            if plain_design is not None and out.n_anomalies > 0 and out.n_normal > 0:
                plain = np.zeros(len(y))
                plain[held_all] = _forest_proba(plain_design, labeled, y_lab, held_all, 0, jobs)
                cells["plain"].append(auc(plain, test))
            else:
                cells["plain"].append(cells["free"][-1])
            if out.switched:
                choices[out.choice] = choices.get(out.choice, 0) + 1
        rec["fracs"][str(p)] = {k: float(np.mean(v)) for k, v in cells.items()}
        for key, tag in (("rule", "below"), ("strict", "below_strict")):
            rec["fracs"][str(p)][tag] = float(np.mean(np.array(cells[key]) < np.array(cells["free"]) - 1.0))
        rec["fracs"][str(p)]["choices"] = choices
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("datasets", nargs="*")
    ap.add_argument("--fracs", default="0.005,0.01,0.02,0.05,0.1,0.2")
    ap.add_argument("--draws", type=int, default=20)
    ap.add_argument("--features", action="store_true",
                    help="offer the models that see the node features, and report the plain forest (loads the datasets)")
    ap.add_argument("--field", action="store_true",
                    help="every fitted model also sees the label field (loads the datasets for their edges)")
    ap.add_argument("--graphs", default=None, metavar="DIR",
                    help="with --features: folder of the graph files <dataset>.npz, for runs made on graph files")
    ap.add_argument("--alpha", type=float, default=LABEL_ALPHA, help="level of the rule's bound (0.05: strict)")
    ap.add_argument("--min-labeled", type=int, default=LABEL_MIN)
    ap.add_argument("--jobs", type=int, default=None, help="parallel jobs of the forests (the results do not depend on it)")
    ap.add_argument("--seed-offset", type=int, default=17, help="draw i labels the nodes with seed 1000 i + offset")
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
                    args.members, args.jobs, args.seed_offset, args.graphs,
                    args.field)
        results[name] = rec
        print("%-19s n=%-7d anomalies %4.1f%%  bank %d  label-free selection: %s%s" % (
            name, rec["n"], rec["anomaly_rate"], rec["bank"], rec["default"], "" if not args.features or rec["features"] else "  (no features)"))
        for p in fracs:
            c = rec["fracs"][str(p)]
            top = max(c["choices"], key=c["choices"].get) if c["choices"] else "-"
            print("   %5.1f%% labels (%6.1f anomalies)  free %5.1f  rule %5.1f  strict %5.1f  | select %5.1f  stack %5.1f%s | switch %3.0f%% -> %s" % (
                100 * p, c["n_anomalies"], c["free"], c["rule"], c["strict"], c["select"], c["stack"],
                "  +feat %5.1f  forest %5.1f  plain %5.1f" % (c["+feat"], c["forest"], c["plain"]) if rec["features"] else "",
                100 * c["switch"], top), flush=True)
        if args.out:
            with open(args.out, "w") as fh:
                json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
