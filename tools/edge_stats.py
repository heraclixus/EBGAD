"""What weight information does a graph hold? Edge structure of datasets as the pipeline loads them.

Usage: python tools/edge_stats.py DATASET [DATASET ...] [--labeled-subgraph] [--out FILE.json]

For every dataset (a name known to data_utils.load_data, or a .npz graph file):

  entries      stored (source, target) entries, self-loops excluded
  pairs        distinct unordered pairs of linked nodes: the edges of the unweighted graph
  both ways    pairs stored in both directions
  repeated     pairs with an entry stored more than once in the same direction
  count varies pairs whose number of stored entries differs from the most common one (the largest in brackets)
  components   connected components, with the number of nodes that have no neighbor in brackets
  stored       weights stored with the graph (used by --edge-weights auto), or "-"

A graph stored as a symmetric matrix has every pair both ways and the same count on every pair, which the
normalized Laplacian does not see. --edge-weights count changes the operator only when the count varies.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def edge_stats(data) -> dict:
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    n = int(data.x.shape[0])
    ei = data.edge_index.cpu().numpy().astype(np.int64)
    loops = ei[0] == ei[1]
    src, dst = ei[0][~loops], ei[1][~loops]
    directed, mult = np.unique(src * n + dst, return_counts=True)
    lo, hi = np.minimum(src, dst), np.maximum(src, dst)
    pairs, count = np.unique(lo * n + hi, return_counts=True)
    d_lo, d_hi = np.minimum(directed // n, directed % n), np.maximum(directed // n, directed % n)
    _, n_dir = np.unique(d_lo * n + d_hi, return_counts=True)
    repeated = np.unique((lo * n + hi)[np.isin(src * n + dst, directed[mult > 1])])
    A = sp.csr_matrix((np.ones(len(pairs)), (pairs // n, pairs % n)), shape=(n, n))
    n_comp, labels = connected_components(A, directed=False)
    stored = getattr(data, "edge_weight", None)
    out = {
        "n": n, "entries": int(len(src)), "pairs": int(len(pairs)), "self_loops": int(loops.sum()),
        "both_ways": int((n_dir == 2).sum()), "repeated": int(len(repeated)),
        "count_max": int(count.max()) if len(count) else 0,
        "count_varies": int((count != np.bincount(count).argmax()).sum()) if len(count) else 0,
        "components": int(n_comp), "largest_component": int(np.bincount(labels).max()),
        "isolated": int((np.bincount(labels) == 1).sum()),
        "stored_weights": None,
    }
    if stored is not None:
        w = np.asarray(stored.cpu().numpy(), dtype=np.float64)
        out["stored_weights"] = {"distinct": int(len(np.unique(w))), "min": float(w.min()), "max": float(w.max())}
    for key in data.keys() if callable(getattr(data, "keys", None)) else data.keys:
        if key.startswith("edge_") and key not in ("edge_index", "edge_weight"):
            out.setdefault("other_edge_fields", []).append(key)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("datasets", nargs="+")
    ap.add_argument("--labeled-subgraph", action="store_true", help="as run_ebgad.py --labeled-subgraph")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    from data_utils import dataset_name, extract_labeled_subgraph, load_data, load_npz_graph
    results = {}
    print("| Dataset | Nodes | Entries | Pairs | Both ways | Repeated | Count varies | Components | Stored weights |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name in args.datasets:
        data = load_npz_graph(name) if name.endswith(".npz") else load_data(name)
        if args.labeled_subgraph:
            data, _ = extract_labeled_subgraph(data)
        s = edge_stats(data)
        results[dataset_name(name)] = s
        w = s["stored_weights"]
        print("| %s | %s | %s | %s | %s (%.1f%%) | %s | %s | %s | %s |" % (
            dataset_name(name), f"{s['n']:,}", f"{s['entries']:,}", f"{s['pairs']:,}", f"{s['both_ways']:,}",
            100.0 * s["both_ways"] / max(s["pairs"], 1), f"{s['repeated']:,}",
            "no" if s["count_varies"] == 0 else "%s pairs (max %d)" % (f"{s['count_varies']:,}", s["count_max"]),
            "%s (%s)" % (f"{s['components']:,}", f"{s['isolated']:,}"), "-" if w is None else "%d values, %.3g to %.3g" % (w["distinct"], w["min"], w["max"])),
            flush=True)
    if args.out:
        with open(args.out, "w") as fh:
            json.dump(results, fh, indent=1)


if __name__ == "__main__":
    main()
