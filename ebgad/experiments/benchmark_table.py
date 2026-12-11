"""Tables of a set of label-free runs: what each way of selecting a score gives, and what edge weights change.

Usage: python ebgad/experiments/benchmark_table.py RESULTS_DIR [--compare OTHER_DIR] [--out FILE.json]

RESULTS_DIR holds the <dataset>.json files written by run_ebgad.py; only those files are read. AUROC (%):

  EQ       the default selection, the mean percentile rank of J* and R
  J*, R    the equilibrium energy and the equilibrium ratio alone
  excess   the pick of the excess-mass rule (--select excess), with its name
  best     the best member of the bank, which needs the labels to be found (an upper reference, not a method)

With --compare the same runs in OTHER_DIR (for example with --edge-weights count) are set next to them.
"""
import argparse
import glob
import json
import os

import numpy as np

ORDER = ["weibo", "reddit", "amazon", "yelpchi", "blogcatalog", "facebook", "acm", "tolokers", "questions",
         "t_finance", "elliptic", "elliptic_plus_plus", "dgraph"]
NAMES = {"weibo": "Weibo", "reddit": "Reddit", "amazon": "Amazon", "yelpchi": "YelpChi", "blogcatalog": "BlogCatalog",
         "facebook": "Facebook", "acm": "ACM", "tolokers": "Tolokers", "questions": "Questions",
         "t_finance": "T-Finance", "elliptic": "Elliptic", "elliptic_plus_plus": "Elliptic++", "dgraph": "DGraph"}
DERIVED = ("EQ", "LABELS")


def load(results_dir):
    runs = {}
    for path in glob.glob(os.path.join(results_dir, "*.json")):
        with open(path) as fh:
            res = json.load(fh)
        if isinstance(res, dict) and "metrics" in res and "selected" in res:
            runs[os.path.basename(path)[:-len(".json")]] = res
    return {k: runs[k] for k in [d for d in ORDER if d in runs] + sorted(set(runs) - set(ORDER))}


def summary(res):
    m = {k: v["auroc"] for k, v in res["metrics"].items()}
    members = {k: v for k, v in m.items() if k not in DERIVED and np.isfinite(v)}
    best = max(members, key=members.get)
    excess = (res.get("selection") or {}).get("excess_pick")
    return {"n": res["n"], "modes": res["k"], "EQ": m.get("EQ"), "J*": m.get("J*"), "R": m.get("R"),
            "excess_pick": excess, "excess": m.get(excess), "best_member": best, "best": members[best],
            "edge_weights": res.get("edge_weights", "none")}


def fmt(v):
    return "-" if v is None or not np.isfinite(v) else "%.1f" % v


def selection_table(rows):
    print("| Dataset | Nodes | Modes | EQ (default) | J* | R | Excess-mass pick | Best member |")
    print("|---|---|---|---|---|---|---|---|")
    for name, r in rows.items():
        print("| %s | %s | %s | %s | %s | %s | %s (`%s`) | %s (`%s`) |" % (
            NAMES.get(name, name), f"{r['n']:,}", f"{r['modes']:,}", fmt(r["EQ"]), fmt(r["J*"]), fmt(r["R"]),
            fmt(r["excess"]), r["excess_pick"], fmt(r["best"]), r["best_member"]))
    cols = ("EQ", "J*", "R", "excess", "best")
    vals = {c: np.array([r[c] for r in rows.values() if r[c] is not None and np.isfinite(r[c])]) for c in cols}
    for tag, f in (("Mean", lambda v: "%.1f" % v.mean()), ("Below 50", lambda v: "%d of %d" % ((v < 50).sum(), len(v))),
                   ("Lowest", lambda v: "%.1f" % v.min())):
        print("| **%s** | | | %s | %s | %s | %s | %s |" % ((tag,) + tuple(f(vals[c]) for c in cols)))


def compare_table(rows, other):
    print("| Dataset | Weights | EQ | with weights | J* | with weights | R | with weights |")
    print("|---|---|---|---|---|---|---|---|")
    for name, r in rows.items():
        if name not in other:
            continue
        o = other[name]
        same = all(r[c] == o[c] for c in ("EQ", "J*", "R", "best"))
        cells = []
        for c in ("EQ", "J*", "R"):
            cells += [fmt(r[c]), "same" if same else fmt(o[c])]
        print("| %s | %s | %s |" % (NAMES.get(name, name), o["edge_weights"], " | ".join(cells)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--compare", default=None, help="a second results directory with the same datasets")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = {k: summary(v) for k, v in load(args.results_dir).items()}
    selection_table(rows)
    out = {"runs": rows}
    if args.compare:
        other = {k: summary(v) for k, v in load(args.compare).items()}
        print()
        compare_table(rows, other)
        out["compare"] = other
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
