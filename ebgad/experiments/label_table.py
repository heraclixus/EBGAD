"""Tables of the label-fraction studies written by label_fraction.py --out.

Usage: python ebgad/experiments/label_table.py RULE.json [--features FEATURES.json] [--permissive PERMISSIVE.json]

RULE.json is the study with the default rule, FEATURES.json the one run with --features, PERMISSIVE.json the one
run with a lower evidence bar (--alpha 0.5 --min-labeled 2). AUROC (%) on the nodes that were not labeled:

  1. per dataset, the label-free selection (on the nodes held out at the smallest fraction) and the rule at
     every label fraction
  2. the same with the node features offered to the rule (with --features)
  3. gain over the label-free selection, mean over the datasets with the worst dataset in brackets, for the
     rule and for the readings that use the labels without a test
  4. the mean number of labeled anomalies behind every cell
"""
import argparse
import json

import numpy as np

from ebgad.experiments.benchmark_table import NAMES, ORDER


def load(path):
    with open(path) as fh:
        res = json.load(fh)
    return {k: res[k] for k in [d for d in ORDER if d in res] + sorted(set(res) - set(ORDER))}


def fractions(res):
    return list(next(iter(res.values()))["fracs"])


def header(first, fracs):
    cols = list(first) + ["%g%%" % (100 * float(f)) for f in fracs]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))


def per_dataset(res, key="rule"):
    fracs = fractions(res)
    header(["Dataset", "Label-free"], fracs)
    for name, r in res.items():
        free = r["fracs"][fracs[0]]["free"]          # on the largest held-out set
        print("| %s | %.1f | %s |" % (NAMES.get(name, name), free, " | ".join("%.1f" % r["fracs"][f][key] for f in fracs)))


def gain_row(tag, res, key):
    cells = []
    for f in fractions(res):
        g = [r["fracs"][f][key] - r["fracs"][f]["free"] for r in res.values()]
        cells.append("%+.1f [%+.1f]" % (round(np.mean(g), 1) + 0.0, round(np.min(g), 1) + 0.0))
    print("| %s | %s |" % (tag, " | ".join(cells)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rule")
    ap.add_argument("--features", default=None)
    ap.add_argument("--permissive", default=None)
    args = ap.parse_args()
    rule = load(args.rule)
    features = load(args.features) if args.features else None
    permissive = load(args.permissive) if args.permissive else None

    per_dataset(rule)
    if features:
        print("\nWith the node features offered to the rule:\n")
        per_dataset(features)
    print("\nGain over the label-free selection, mean [worst dataset]:\n")
    header(["Reading"], fractions(rule))
    gain_row("the rule", rule, "rule")
    if features:
        gain_row("the rule with the node features", features, "rule")
    if permissive:
        gain_row("the rule with a lower bar", permissive, "rule")
    gain_row("best member on the labeled nodes, no test", rule, "select")
    gain_row("stack, no test", rule, "stack")
    if features:
        gain_row("stack+features, no test", features, "+feat")
    print("\nLabeled anomalies (mean over the draws):\n")
    header(["Dataset"], fractions(rule))
    for name, r in rule.items():
        print("| %s | %s |" % (NAMES.get(name, name), " | ".join("%.1f" % r["fracs"][f]["n_anomalies"] for f in r["fracs"])))


if __name__ == "__main__":
    main()
