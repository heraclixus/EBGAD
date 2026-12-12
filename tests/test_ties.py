"""Nodes the model cannot tell apart get the same score, so a result does not depend on rounding."""
import numpy as np

from conftest import fixture_path
from ebgad.scores import merge_ties

TWINS = 30


def test_merge_ties_joins_values_that_agree_up_to_rounding():
    rng = np.random.default_rng(0)
    base = np.array([5.0, 5.0, 5.0, 7.0, -2.0, -2.0, 1e3])
    noisy = base * (1.0 + 1e-13 * rng.standard_normal(base.size))
    out = merge_ties(noisy)
    assert out[0] == out[1] == out[2] and out[4] == out[5]
    assert len(np.unique(out)) == 4
    np.testing.assert_allclose(out, base, rtol=1e-12)
    np.testing.assert_array_equal(merge_ties(out), out)                      # nothing left to merge


def test_merge_ties_keeps_distinct_values_and_their_order():
    rng = np.random.default_rng(1)
    s = rng.standard_normal(2000) ** 3
    np.testing.assert_array_equal(merge_ties(s), s)
    close = np.array([1.0, 1.0 + 1e-6, 1.0 + 2e-6])                          # close, but far above rounding
    np.testing.assert_array_equal(merge_ties(close), close)
    noisy = np.repeat(s[:500], 4) * (1.0 + 1e-13 * rng.standard_normal(2000))
    out = merge_ties(noisy)
    assert len(np.unique(out)) == 500
    assert (np.diff(out[np.argsort(noisy, kind="stable")]) >= 0).all()       # never reorders two nodes


def test_merge_ties_treats_rounding_around_zero_as_zero():
    s = np.array([3.0, 1e-31, 4e-30, 0.0, 2.0, np.nan, np.inf, -np.inf])
    out = merge_ties(s)
    assert out[1] == out[2] == out[3] == 0.0
    assert out[0] == 3.0 and out[4] == 2.0
    assert np.isnan(out[5]) and out[6] == np.inf and out[7] == -np.inf
    assert merge_ties(np.array([1.0])).tolist() == [1.0] and merge_ties(np.array([])).size == 0


def twin_graph(path, order):
    """The fixture graph plus TWINS nodes with one feature vector, all attached to the same node.

    A third of the twins are labeled anomalous, so the AUROC depends on how the twins are ordered.
    """
    z = np.load(fixture_path("iso600_s5"))
    x, ei, y = z["x"], z["edge_index"], z["y"]
    n = x.shape[0]
    twins = n + np.arange(TWINS)
    x = np.concatenate([x, np.repeat(x[:1] + 0.5, TWINS, axis=0)])
    hub = np.full(TWINS, int(ei[0, 0]))
    ei = np.concatenate([ei, np.stack([hub, twins]), np.stack([twins, hub])], axis=1)
    y = np.concatenate([y, np.zeros(TWINS, dtype=y.dtype)])
    y[twins[: TWINS // 3]] = 1
    new = np.empty(n + TWINS, dtype=np.int64)                                 # new[i] = position of node i
    new[order] = np.arange(n + TWINS)
    np.savez(path, x=x[order], edge_index=new[ei], y=y[order])
    return new[twins]


def test_twin_nodes_share_their_scores_and_the_result_ignores_the_node_order(pipeline, tmp_path):
    n = np.load(fixture_path("iso600_s5"))["x"].shape[0] + TWINS
    runs = []
    for tag, order in (("a", np.arange(n)), ("b", np.random.default_rng(7).permutation(n))):
        path = str(tmp_path / f"twins_{tag}.npz")
        twins = twin_graph(path, order)
        res, scores, _ = pipeline(path, sub=tag)
        for name in res["metrics"]:
            assert np.ptp(scores[name][twins]) == 0.0, name                  # exactly equal, not almost
        runs.append(res["metrics"])
    assert sorted(runs[0]) == sorted(runs[1])
    for name in runs[0]:
        assert abs(runs[0][name]["auroc"] - runs[1][name]["auroc"]) < 1e-9, name
        assert abs(runs[0][name]["auprc"] - runs[1][name]["auprc"]) < 1e-9, name
