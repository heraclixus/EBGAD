"""Weighted graphs: the Laplacian builders, and the pipeline on graph files with edge weights."""
import os

import numpy as np
import pytest
import torch

from conftest import FIXTURES
from test_reference import assert_same_scores

from bridge.graph_ops import compute_laplacian, compute_sparse_laplacian, symmetric_edge_weights
from soc.soc_bridge import (compute_affinity_refined_laplacian, compute_affinity_refined_laplacian_sparse,
                            compute_local_affinity)


def fixture_arrays(graph="iso600_s5"):
    z = np.load(os.path.join(FIXTURES, graph + ".npz"))
    return z["x"], z["edge_index"], z["y"]


def messy_graph(n=40, e=300, seed=0):
    """Directed edges with repeats and self-loops."""
    rng = np.random.default_rng(seed)
    ei = rng.integers(0, n, size=(2, e))
    ei[:, :5] = ei[0, :5]                    # self-loops
    ei = np.concatenate([ei, ei[:, 10:30], ei[::-1, 40:70]], axis=1)   # repeats and reciprocated pairs
    return torch.from_numpy(ei), n


def dense_weights(ei, w, n, reduce):
    """Reference implementation: combine the entries of every unordered pair by brute force."""
    pairs = {}
    for (a, b), v in zip(ei.T.tolist(), w.tolist()):
        pairs.setdefault((min(a, b), max(a, b)), []).append(v)
    W = np.zeros((n, n))
    for (a, b), vals in pairs.items():
        W[a, b] = W[b, a] = {"max": max, "add": sum, "mean": lambda v: sum(v) / len(v)}[reduce](vals)
    return W


@pytest.mark.parametrize("reduce", ["max", "add", "mean"])
def test_symmetric_edge_weights_matches_brute_force(reduce):
    ei, n = messy_graph()
    w = torch.from_numpy(np.random.default_rng(1).uniform(0.1, 3.0, ei.shape[1]))
    es, ws = symmetric_edge_weights(ei, n, w, reduce)
    W = np.zeros((n, n))
    W[es[0].numpy(), es[1].numpy()] = ws.numpy()
    np.testing.assert_allclose(W, dense_weights(ei.numpy(), w.numpy(), n, reduce), rtol=1e-6)
    assert np.array_equal(W, W.T)
    key = es[0] * n + es[1]
    assert bool((key[1:] > key[:-1]).all())          # sorted, no duplicate entry


def test_zero_weights_are_dropped_and_bad_weights_rejected():
    ei, n = messy_graph()
    w = torch.ones(ei.shape[1])
    w[::2] = 0.0
    es, ws = symmetric_edge_weights(ei, n, w, "add")
    assert bool((ws > 0).all())
    with pytest.raises(ValueError):
        symmetric_edge_weights(ei, n, -w, "max")
    with pytest.raises(ValueError):
        symmetric_edge_weights(ei, n, w[:-1], "max")
    with pytest.raises(ValueError):
        symmetric_edge_weights(ei, n, w, "median")


@pytest.mark.parametrize("variant", ["sym", "comb"])
def test_unit_weights_give_the_unweighted_laplacian(variant):
    ei, n = messy_graph()
    ones = torch.ones(ei.shape[1])
    assert torch.equal(compute_laplacian(ei, n, variant), compute_laplacian(ei, n, variant, edge_weight=ones))
    a = compute_sparse_laplacian(ei, n, variant).to_dense()
    b = compute_sparse_laplacian(ei, n, variant, edge_weight=ones).to_dense()
    assert torch.equal(a, b)


def test_unit_weights_give_the_unweighted_affinity_operators():
    x, ei, _ = fixture_arrays()
    x, ei, n = torch.from_numpy(x).float(), torch.from_numpy(ei), x.shape[0]
    ones = torch.ones(ei.shape[1])
    assert torch.equal(compute_local_affinity(x, ei, n), compute_local_affinity(x, ei, n, ones))
    assert torch.equal(compute_affinity_refined_laplacian(ei, x, n),
                       compute_affinity_refined_laplacian(ei, x, n, edge_weight=ones))
    assert torch.equal(compute_affinity_refined_laplacian_sparse(ei, x, n).to_dense(),
                       compute_affinity_refined_laplacian_sparse(ei, x, n, edge_weight=ones).to_dense())


@pytest.mark.parametrize("reduce", ["max", "add", "mean"])
def test_weighted_laplacian_properties(reduce):
    ei, n = messy_graph()
    w = torch.from_numpy(np.random.default_rng(2).uniform(0.1, 3.0, ei.shape[1]))
    L = compute_laplacian(ei, n, "sym", edge_weight=w, reduce=reduce).double()
    Ls = compute_sparse_laplacian(ei, n, "sym", edge_weight=w, reduce=reduce).to_dense().double()
    np.testing.assert_allclose(L.numpy(), Ls.numpy(), atol=1e-6)                 # dense and sparse agree
    np.testing.assert_allclose(L.numpy(), L.numpy().T, atol=1e-7)
    lam = np.linalg.eigvalsh(L.numpy())
    assert lam.min() > -1e-5 and lam.max() < 2 + 1e-5                           # spectrum in [0, 2]
    L10 = compute_laplacian(ei, n, "sym", edge_weight=10 * w, reduce=reduce).double()
    np.testing.assert_allclose(L.numpy(), L10.numpy(), atol=1e-6)               # invariant to the weight unit
    Lc = compute_laplacian(ei, n, "comb", edge_weight=w, reduce=reduce).double().numpy()
    W = dense_weights(ei.numpy(), w.numpy(), n, reduce)
    np.testing.assert_allclose(Lc, np.diag(W.sum(1)) - W, rtol=1e-5, atol=1e-5)  # D - W with weighted degrees


def test_count_weights_double_reciprocated_pairs():
    ei = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 3]])      # 0<->1 both ways, 1->2 and 2->3 one way
    es, ws = symmetric_edge_weights(ei, 4, torch.ones(4), "add")
    W = torch.zeros(4, 4)
    W[es[0], es[1]] = ws
    assert W[0, 1] == 2 and W[1, 2] == 1 and W[2, 3] == 1


def test_matrix_free_laplacian_takes_weights():
    from ebgad.ebsmooth import laplacian_csr
    ei, n = messy_graph()
    w = torch.from_numpy(np.random.default_rng(3).uniform(0.1, 3.0, ei.shape[1]))
    L = laplacian_csr(ei, n, edge_weight=w, reduce="add").toarray()
    np.testing.assert_allclose(L, compute_laplacian(ei, n, "sym", edge_weight=w, reduce="add").numpy(), atol=1e-6)


def test_loaders_keep_weights_aligned(tmp_path):
    from data_utils import extract_labeled_subgraph, load_data, relabel_nodes
    x, ei, y = fixture_arrays()
    w = np.random.default_rng(4).uniform(0.5, 2.0, ei.shape[1])
    y = y.copy()
    y[:50] = -1
    path = str(tmp_path / "weighted.npz")
    np.savez(path, x=x, edge_index=ei, y=y, edge_weight=w)
    data = load_data(path)
    np.testing.assert_allclose(data.edge_weight.numpy(), w)
    n = x.shape[0]
    full = lambda d: compute_laplacian(d.edge_index, d.num_nodes, edge_weight=d.edge_weight)
    perm = np.random.RandomState(7).permutation(n)
    moved = relabel_nodes(data, 7)
    np.testing.assert_allclose(full(moved).numpy(), full(data).numpy()[np.ix_(perm, perm)], atol=1e-6)
    sub, mask = extract_labeled_subgraph(data)
    keep = np.where(mask.numpy())[0]
    W = dense_weights(ei, w, n, "max")[np.ix_(keep, keep)]
    es, ws = symmetric_edge_weights(sub.edge_index, sub.num_nodes, sub.edge_weight)
    Wsub = np.zeros_like(W)
    Wsub[es[0].numpy(), es[1].numpy()] = ws.numpy()
    np.testing.assert_allclose(Wsub, W, rtol=1e-6)


# ---------------------------------------------------------------- the pipeline on weighted graph files

def write_graph(path, x, ei, y, w=None):
    arrays = dict(x=x, edge_index=ei, y=y)
    if w is not None:
        arrays["edge_weight"] = w
    np.savez(path, **arrays)
    return str(path)


def test_unit_weights_change_nothing(tmp_path, pipeline):
    x, ei, y = fixture_arrays()
    path = write_graph(tmp_path / "iso600_s5.npz", x, ei, y, np.ones(ei.shape[1]))
    res, scores, _ = pipeline(path)
    assert res["edge_weights"] == "data"
    res0, unweighted, _ = pipeline("iso600_s5", sub="unweighted")
    assert res0["edge_weights"] == "none"
    assert_same_scores(scores, unweighted, rtol=1e-12)


def test_stored_weights_can_be_ignored(tmp_path, pipeline):
    x, ei, y = fixture_arrays()
    w = np.random.default_rng(5).uniform(0.2, 5.0, ei.shape[1])
    path = write_graph(tmp_path / "iso600_s5.npz", x, ei, y, w)
    res, scores, _ = pipeline(path, ["--edge-weights", "none"])
    assert res["edge_weights"] == "none"
    _, unweighted, _ = pipeline("iso600_s5", sub="unweighted")
    assert_same_scores(scores, unweighted, rtol=1e-12)
    res_w, scores_w, _ = pipeline(path, sub="weighted")
    assert res_w["edge_weights"] == "data"
    assert not np.allclose(scores_w["J*"], scores["J*"], rtol=1e-3)     # the weights are used


def test_zero_weight_equals_removed_edge(tmp_path, pipeline):
    x, ei, y = fixture_arrays()
    rng = np.random.default_rng(6)
    und = ei[:, ei[0] < ei[1]]                                  # the fixture stores both directions
    drop = rng.random(und.shape[1]) < 0.2
    kept = np.concatenate([und[:, ~drop], und[::-1, ~drop]], axis=1)
    w = np.where(np.concatenate([drop, drop]), 0.0, 1.0)
    both = np.concatenate([und, und[::-1]], axis=1)
    _, with_zero, _ = pipeline(write_graph(tmp_path / "zero.npz", x, both, y, w), sub="zero")
    _, removed, _ = pipeline(write_graph(tmp_path / "removed.npz", x, kept, y), sub="removed")
    assert_same_scores(with_zero, removed)


def test_count_weights_are_the_symmetrized_matrix():
    """W = A + A^T: a self-loop is its own reverse, so it counts twice like a pair stored both ways."""
    from types import SimpleNamespace
    from ebgad.prep import resolve_edge_weights
    ei = torch.tensor([[0, 1, 1, 2, 2], [1, 0, 2, 2, 3]])      # 0<->1, 1->2, a loop on 2, 2->3
    data = SimpleNamespace(edge_index=ei, x=torch.zeros(4, 1))
    w, reduce, label = resolve_edge_weights(data, "count")
    assert (label, reduce) == ("count", "add")
    A = torch.zeros(4, 4, dtype=torch.float64)
    A[ei[0], ei[1]] = 1.0
    es, ws = symmetric_edge_weights(ei, 4, w, reduce)
    W = torch.zeros(4, 4, dtype=torch.float64)
    W[es[0], es[1]] = ws.double()
    assert torch.equal(W, A + A.T)


def test_count_on_a_symmetric_graph_is_the_unweighted_run(tmp_path, pipeline):
    """Stored both ways, with self-loops: every pair has the same count, so nothing may change."""
    x, ei, y = fixture_arrays()
    loops = np.arange(0, x.shape[0], 3)
    looped = np.concatenate([ei, np.stack([loops, loops])], axis=1)
    path = write_graph(tmp_path / "looped.npz", x, looped, y)
    res, counted, text = pipeline(path, ["--edge-weights", "count"], sub="count")
    assert res["edge_weights"] == "count-uniform" and res["weight_reduce"] is None
    assert "unweighted graph is used" in text
    res0, plain, _ = pipeline(path, sub="plain")
    assert res0["k"] == res["k"]
    for name in plain:
        np.testing.assert_array_equal(counted[name], plain[name])


def test_count_mode_equals_explicit_counts(tmp_path, pipeline):
    x, ei, y = fixture_arrays()
    rng = np.random.default_rng(8)
    und = ei[:, ei[0] < ei[1]]
    one_way = rng.random(und.shape[1]) < 0.5                    # half of the pairs lose one direction
    directed = np.concatenate([und, und[::-1, ~one_way]], axis=1)
    res, counted, _ = pipeline(write_graph(tmp_path / "directed.npz", x, directed, y), ["--edge-weights", "count"], sub="count")
    assert res["edge_weights"] == "count" and res["weight_reduce"] == "add"
    explicit = write_graph(tmp_path / "explicit.npz", x, directed, y, np.ones(directed.shape[1]))
    _, added, _ = pipeline(explicit, ["--weight-reduce", "add"], sub="explicit")
    assert_same_scores(counted, added)
    _, binary, _ = pipeline(write_graph(tmp_path / "binary.npz", x, directed, y), sub="binary")
    assert not np.allclose(counted["J*"], binary["J*"], rtol=1e-3)


def test_weighted_scores_do_not_depend_on_node_order(tmp_path, pipeline):
    x, ei, y = fixture_arrays()
    w = np.random.default_rng(9).uniform(0.2, 5.0, ei.shape[1])
    res, _, _ = pipeline(write_graph(tmp_path / "weighted.npz", x, ei, y, w), ["--permute-check"])
    assert min(res["permute_check"]["spearman"].values()) > 0.999


def test_weighted_affinity_operator_runs(tmp_path, pipeline):
    x, ei, y = fixture_arrays()
    w = np.random.default_rng(10).uniform(0.2, 5.0, ei.shape[1])
    res, scores, _ = pipeline(write_graph(tmp_path / "weighted.npz", x, ei, y, w),
                              ["--template", "affinity", "--graph", "affinity"])
    assert res["edge_weights"] == "data" and np.isfinite(scores["J*"]).all()
