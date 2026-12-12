"""Tables of a set of label-free runs: what each way of selecting a score gives, and what edge weights change.

Usage: python ebgad/experiments/benchmark_table.py RESULTS_DIR [--compare OTHER_DIR ...] [--out FILE.json]

RESULTS_DIR holds the <dataset>.json files written by run_ebgad.py; only those files are read. AUROC (%):

  EQ       the default selection, the mean percentile rank of J* and R
  EQ-G     the same averaged over every bandwidth of the grid (--select grid)
  J*, R    the equilibrium energy and the equilibrium ratio alone
  excess   the pick of the excess-mass rule (--select excess), with its name
  best     the best member of the bank, which needs the labels to be found (an upper reference, not a method)

With --compare the same runs in each OTHER_DIR (for example with --edge-weights count, or --graph affinity) are
set next to them; "same" marks a run whose weights turned out equal on every pair, which is the first run again,
and a star a run whose computed modes are all nullspace.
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
DERIVED = ("EQ", "EQ-G", "LABELS")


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
    grid = m.get("EQ-G", m.get("EQ")) if "grid_bank" in res else None       # one bandwidth: EQ-G is EQ
    return {"n": res["n"], "modes": res["k"], "EQ": m.get("EQ"), "EQ-G": grid, "J*": m.get("J*"), "R": m.get("R"),
            "gamma": res.get("gamma"), "rho": res.get("rho"), "kappa": res.get("kappa"), "fit": res.get("fit", "modes"),
            "excess_pick": excess, "excess": m.get(excess), "best_member": best, "best": members[best],
            "edge_weights": res.get("edge_weights", "none"), "graph": res.get("graph", "original"),
            "modes_computed": res.get("modes_computed"), "null_modes": res.get("null_modes"),
            "degenerate": bool(res.get("degenerate", False))}


def fmt(v):
    return "-" if v is None or not np.isfinite(v) else "%.1f" % v


def selection_table(rows):
    grid = any(r["EQ-G"] is not None for r in rows.values())
    cols = ("EQ",) + (("EQ-G",) if grid else ()) + ("J*", "R", "excess", "best")
    print("| Dataset | Nodes | Modes | EQ (default) | " + ("EQ-G | " if grid else "") + "J* | R | Excess-mass pick | Best member |")
    print("|" + "---|" * (3 + len(cols)))
    for name, r in rows.items():
        cells = [fmt(r["EQ"])] + ([fmt(r["EQ-G"])] if grid else []) + [fmt(r["J*"]), fmt(r["R"])]
        print("| %s | %s | %s | %s | %s (`%s`) | %s (`%s`) |" % (
            NAMES.get(name, name), f"{r['n']:,}", f"{r['modes']:,}", " | ".join(cells),
            fmt(r["excess"]), r["excess_pick"], fmt(r["best"]), r["best_member"]))
    vals = {c: np.array([r[c] for r in rows.values() if r[c] is not None and np.isfinite(r[c])]) for c in cols}
    for tag, f in (("Mean", lambda v: "%.1f" % v.mean()), ("Below 50", lambda v: "%d of %d" % ((v < 50).sum(), len(v))),
                   ("Lowest", lambda v: "%.1f" % v.min())):
        print("| **%s** | | | %s |" % (tag, " | ".join(f(vals[c]) for c in cols)))


def variant(rows):
    """What distinguishes a set of runs from the plain ones: affinity weights, stored weights or counts."""
    graphs = {r["graph"] for r in rows.values()}
    weights = {r["edge_weights"] for r in rows.values()} - {"none"}
    if graphs == {"affinity"}:
        return "affinity"
    return "count" if any(w.startswith("count") for w in weights) else ("stored" if weights else "other")


def compare_table(rows, others):
    tags = list(others)
    head = []
    for c in ("EQ", "J*", "R"):
        head += [c] + ["%s" % t for t in tags]
    print("| Dataset | " + " | ".join(head) + " |")
    print("|" + "---|" * (len(head) + 1))
    for name, r in rows.items():
        cells = []
        for c in ("EQ", "J*", "R"):
            cells.append(fmt(r[c]))
            for t in tags:
                o = others[t].get(name)
                cells.append("-" if o is None else "same" if o["edge_weights"] == "count-uniform"
                             else fmt(o[c]) + ("\\*" if o["degenerate"] else ""))
        print("| %s | %s |" % (NAMES.get(name, name), " | ".join(cells)))
    means = []
    for c in ("EQ", "J*", "R"):
        means.append("%.1f" % np.mean([r[c] for r in rows.values()]))
        for t in tags:
            vals = [others[t][n][c] for n in rows if n in others[t]]
            means.append("%.1f" % np.mean(vals) if len(vals) == len(rows) else "-")
    print("| **Mean** | %s |" % " | ".join(means))
    if any(o["degenerate"] for t in tags for o in others[t].values()):
        print("\n\\* every computed mode of this run is in the Laplacian nullspace (`degenerate` in its result file).")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_dir")
    ap.add_argument("--compare", nargs="+", default=[], help="other results directories with the same datasets")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rows = {k: summary(v) for k, v in load(args.results_dir).items()}
    selection_table(rows)
    out = {"runs": rows}
    if args.compare:
        others = {}
        for path in args.compare:
            other = {k: summary(v) for k, v in load(path).items()}
            others[variant(other)] = other
        print()
        compare_table(rows, others)
        out["compare"] = others
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
