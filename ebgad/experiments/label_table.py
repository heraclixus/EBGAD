"""Tables of the label-fraction studies written by label_fraction.py --out.

Usage: python ebgad/experiments/label_table.py RULE.json [--features FEATURES.json] [--field RULE_FIELD.json]
                                               [--features-field FEATURES_FIELD.json]

RULE.json is the study with the default rule and FEATURES.json the one run with --features; RULE_FIELD.json and
FEATURES_FIELD.json are the same two studies run with --field (the label field, an option). Each holds the rule
at the default evidence bar and at the strict one (alpha 0.05). AUROC (%) on the nodes that were not labeled:

  1. per dataset, the label-free selection (on the nodes held out at the smallest fraction) and the rule at
     every label fraction
  2. the same with the node features offered to the rule (with --features), and next to it a random forest on
     the features and their neighbor means alone, which uses nothing of this package
  3. gain over the label-free selection, mean over the datasets with the worst dataset in brackets, for the
     rule at both bars, for the readings that use the labels without a check, for the plain forest, and for the
     rule and the forest with the label field (with --field, --features-field)
  4. the share of draws in which the rule ended more than one point under the label-free selection
  5. the mean number of labeled anomalies behind every cell
  6. with --field or --features-field: per dataset, the rule with the label field minus the rule without it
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


def per_dataset(res, key="rule", beside=None):
    """One row per dataset; with ``beside`` every cell is "rule / beside" (for example the plain forest)."""
    fracs = fractions(res)
    header(["Dataset", "Label-free"], fracs)
    cell = (lambda c: "%.1f" % c[key]) if beside is None else (lambda c: "%.1f / %.1f" % (c[key], c[beside]))
    for name, r in res.items():
        free = r["fracs"][fracs[0]]["free"]          # on the largest held-out set
        print("| %s | %.1f | %s |" % (NAMES.get(name, name), free, " | ".join(cell(r["fracs"][f]) for f in fracs)))
    means = ["%.1f" % np.mean([r["fracs"][fracs[0]]["free"] for r in res.values()])]
    for f in fracs:
        means.append(cell({k: np.mean([r["fracs"][f][k] for r in res.values()]) for k in (key, beside) if k}))
    print("| **Mean** | %s |" % " | ".join(means))


def below_row(tag, res, key="below"):
    cells = ["%.1f%%" % (100 * np.mean([r["fracs"][f][key] for r in res.values()])) for f in fractions(res)]
    print("| %s | %s |" % (tag, " | ".join(cells)))


def has(res, key):
    return bool(res) and all(key in r["fracs"][f] for r in res.values() for f in r["fracs"])


def gain_row(tag, res, key):
    cells = []
    for f in fractions(res):
        g = [r["fracs"][f][key] - r["fracs"][f]["free"] for r in res.values()]
        cells.append("%+.1f [%+.1f]" % (round(np.mean(g), 1) + 0.0, round(np.min(g), 1) + 0.0))
    print("| %s | %s |" % (tag, " | ".join(cells)))


def difference(with_field, without):
    """One row per dataset: the rule of ``with_field`` minus the rule of ``without`` (the same draws)."""
    fracs = fractions(without)
    header(["Dataset"], fracs)
    rows = {name: [with_field[name]["fracs"][f]["rule"] - r["fracs"][f]["rule"] for f in fracs]
            for name, r in without.items() if name in with_field}
    for name, row in rows.items():
        print("| %s | %s |" % (NAMES.get(name, name), " | ".join("%+.1f" % (round(v, 1) + 0.0) for v in row)))
    print("| **Mean** | %s |" % " | ".join("%+.1f" % (round(v, 1) + 0.0) for v in np.mean(list(rows.values()), axis=0)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rule")
    ap.add_argument("--features", default=None)
    ap.add_argument("--field", default=None, help="the study without --features run with --field")
    ap.add_argument("--features-field", default=None, help="the study with --features run with --field")
    args = ap.parse_args()
    rule = load(args.rule)
    features = load(args.features) if args.features else None
    rule_field = load(args.field) if args.field else None
    features_field = load(args.features_field) if args.features_field else None

    per_dataset(rule)
    if features:
        plain = has(features, "plain")
        print("\nWith the node features offered to the rule" + (" (the rule / a plain forest on the features and "
              "their neighbor means, which uses no score of this package):\n" if plain else ":\n"))
        per_dataset(features, beside="plain" if plain else None)
    print("\nGain over the label-free selection, mean [worst dataset]:\n")
    header(["Reading"], fractions(rule))
    gain_row("the rule", rule, "rule")
    if has(rule, "strict"):
        gain_row("the rule at the strict bar (alpha 0.05)", rule, "strict")
    gain_row("best member on the labeled nodes, no check", rule, "select")
    gain_row("stack, no check", rule, "stack")
    if rule_field:
        gain_row("the rule with the label field", rule_field, "rule")
    if features:
        gain_row("the rule with the node features", features, "rule")
        if has(features, "strict"):
            gain_row("the rule with the node features at the strict bar", features, "strict")
        gain_row("stack+features, no check", features, "+feat")
        if has(features, "forest"):
            gain_row("forest on bank, features and neighbor means, no check", features, "forest")
        if has(features, "plain"):
            gain_row("plain forest on features and neighbor means, no check", features, "plain")
    if features_field:
        gain_row("the rule with the node features and the label field", features_field, "rule")
        if has(features_field, "strict"):
            gain_row("the rule with the node features and the label field at the strict bar", features_field, "strict")
        if has(features_field, "forest"):
            gain_row("forest on bank, features, neighbor means and label field, no check", features_field, "forest")
    if has(rule, "below"):
        print("\nDraws in which the rule ended more than one point under the label-free selection:\n")
        header(["Rule"], fractions(rule))
        below_row("the rule", rule)
        if has(rule, "below_strict"):
            below_row("at the strict bar", rule, "below_strict")
        if has(features, "below"):
            below_row("with the node features", features)
        if has(features, "below_strict"):
            below_row("with the node features, at the strict bar", features, "below_strict")
        if has(rule_field, "below"):
            below_row("with the label field", rule_field)
        if has(features_field, "below"):
            below_row("with the node features and the label field", features_field)
    print("\nLabeled anomalies (mean over the draws):\n")
    header(["Dataset"], fractions(rule))
    for name, r in rule.items():
        print("| %s | %s |" % (NAMES.get(name, name), " | ".join("%.1f" % r["fracs"][f]["n_anomalies"] for f in r["fracs"])))
    if rule_field:
        print("\nWhat the label field adds: the rule with it minus the rule without it, no node features:\n")
        difference(rule_field, rule)
    if features_field and features:
        print("\nWhat the label field adds: the rule with it minus the rule without it, with the node features:\n")
        difference(features_field, features)


if __name__ == "__main__":
    main()
