"""The pipeline must reproduce the outputs stored in tests/fixtures/reference.

Each reference is run_ebgad.py on a fixture graph with the options below. A change that moves any of these
numbers has changed the method, not only the code. The references were written on macOS (arm64); on Linux the
single-precision steps (PCA, the affinity operator, LOBPCG) move the fit by up to 5e-7 and a few scores by up to
3e-3 in relative terms, with identical rankings, and the tolerances below allow for that and no more.
"""
import json
import os

import numpy as np
import pytest
from scipy.stats import spearmanr

from conftest import FIXTURES

CASES = {
    "sbm1500_s0": ("sbm1500_s0", []),
    "sbm1500_s0_affinity": ("sbm1500_s0", ["--template", "affinity", "--graph", "affinity"]),
    "sbm1500_s0_hier_tg": ("sbm1500_s0", ["--hier", "--tg"]),
    "sbm1500_s0_k800": ("sbm1500_s0", ["--k", "800"]),
    "sbm1500_s0_pca3": ("sbm1500_s0", ["--pca", "3"]),
    "sbm1500_s0_pca3_paper": ("sbm1500_s0", ["--pca", "3", "--pca-order", "paper"]),
    "iso600_s5": ("iso600_s5", []),
}


def reference(name):
    with open(os.path.join(FIXTURES, "reference", name + ".json")) as fh:
        res = json.load(fh)
    z = np.load(os.path.join(FIXTURES, "reference", name + "_scores.npz"))
    return res, {k: z[k] for k in z.files}


def assert_same_scores(got, want, rtol=1e-5):
    """Two runs on the same machine: every score agrees entry by entry."""
    assert sorted(got) == sorted(want)
    for key in want:
        a = np.nan_to_num(np.asarray(got[key], dtype=np.float64))
        b = np.nan_to_num(np.asarray(want[key], dtype=np.float64))
        np.testing.assert_allclose(a, b, rtol=rtol, atol=1e-8, err_msg=key)


def assert_matches_reference(got, want, max_diff=1e-2, min_rank_corr=0.9999):
    """A run against a stored reference, possibly written on another platform: same ranking, close values."""
    assert sorted(got) == sorted(want)
    for key in want:
        a = np.nan_to_num(np.asarray(got[key], dtype=np.float64))
        b = np.nan_to_num(np.asarray(want[key], dtype=np.float64))
        scale = np.abs(b).max()
        assert np.abs(a - b).max() <= max_diff * scale + 1e-12, key
        if key != "y" and b.std() > 0:
            assert spearmanr(a, b).correlation >= min_rank_corr, key


@pytest.mark.parametrize("name", sorted(CASES))
def test_reproduces_reference(name, pipeline):
    graph, extra = CASES[name]
    res, scores, _ = pipeline(graph, extra)
    want, want_scores = reference(name)
    for key in ("n", "d", "k", "gamma", "kappa", "selected", "template", "graph"):
        assert res[key] == want[key], key
    for key in ("rho", "ml", "ml_jac"):
        assert res[key] == pytest.approx(want[key], rel=1e-5), key
    assert_matches_reference(scores, want_scores)
    for stat, m in want["metrics"].items():
        if np.isfinite(m["auroc"]):
            assert res["metrics"][stat]["auroc"] == pytest.approx(m["auroc"], abs=0.05), stat


def test_relabeling_gate_and_null_check(pipeline):
    """A random relabeling of the nodes must not change any score, and the closed-form nulls must hold."""
    res, _, _ = pipeline("iso600_s5", ["--permute-check", "--null-check", "20"])
    spearman = res["permute_check"]["spearman"]
    assert min(spearman.values()) > 0.999
    ks = [v["ks"] for v in res["null_check"].values()]
    assert np.median(ks) < 0.05


def test_graph_file_without_labels(tmp_path, pipeline):
    """A graph file without y gives the same scores and no metric."""
    z = np.load(os.path.join(FIXTURES, "iso600_s5.npz"))
    path = str(tmp_path / "unlabeled.npz")
    np.savez(path, x=z["x"], edge_index=z["edge_index"])
    res, scores, _ = pipeline(path)
    _, labeled, _ = pipeline("iso600_s5", sub="labeled")
    assert_same_scores({k: v for k, v in scores.items() if k != "y"}, {k: v for k, v in labeled.items() if k != "y"})
    assert (scores["y"] == -1).all()
    assert all(not np.isfinite(m["auroc"]) for m in res["metrics"].values())
