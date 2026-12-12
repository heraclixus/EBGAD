"""Partial labels: the AUROC machinery, the override rule, and the entry-point option."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from conftest import ROOT

from ebgad.labels import (LABEL_ALPHA, auc_components, forest_scores, neighbor_means, paired_auc_difference,
                          reveal_labels, stacked_scores, use_labels)


def toy(n=3000, rate=0.05, seed=0):
    """Labels and a small bank: a good score, a weak one, pure noise, and the good one upside down."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(int)
    good = 2.0 * y + rng.standard_normal(n)             # AUROC about 0.92
    weak = 0.5 * y + rng.standard_normal(n)             # about 0.64
    return y, {"good": good, "weak": weak, "noise": rng.standard_normal(n), "upside_down": -good}


def labeled_sample(y, n_pos, n_neg, seed=0):
    rng = np.random.default_rng(seed)
    idx = np.concatenate([rng.choice(np.where(y == 1)[0], n_pos, replace=False),
                          rng.choice(np.where(y == 0)[0], n_neg, replace=False)])
    return idx, y[idx]


def heldout_auc(y, score, labeled):
    test = np.ones(len(y), bool)
    test[labeled] = False
    return roc_auc_score(y[test], score[test])


# ---------------------------------------------------------------- AUROC and its paired variance

def brute_components(s, y):
    pos, neg = s[y == 1], s[y == 0]
    psi = (pos[:, None] > neg[None, :]) + 0.5 * (pos[:, None] == neg[None, :])
    return psi.mean(axis=1), psi.mean(axis=0)


def test_auc_components_match_definitions():
    rng = np.random.default_rng(1)
    y = (rng.random(200) < 0.3).astype(int)
    S = np.column_stack([y + rng.standard_normal(200), np.round(rng.standard_normal(200), 1), rng.integers(0, 3, 200)])
    auc, V10, V01 = auc_components(S, y)       # the last two columns have ties
    for k in range(S.shape[1]):
        assert auc[k] == pytest.approx(roc_auc_score(y, S[:, k]), abs=1e-12)
        b10, b01 = brute_components(S[:, k], y)
        np.testing.assert_allclose(V10[:, k], b10, atol=1e-12)
        np.testing.assert_allclose(V01[:, k], b01, atol=1e-12)


def test_paired_difference_is_delong():
    rng = np.random.default_rng(2)
    y = (rng.random(300) < 0.2).astype(int)
    a = y + rng.standard_normal(300)
    b = a + 0.5 * rng.standard_normal(300)      # correlated with a
    auc, V10, V01 = auc_components(np.column_stack([a, b]), y)
    delta, var = paired_auc_difference(V10[:, [1]], V01[:, [1]], V10[:, 0], V01[:, 0])
    m, n = int(y.sum()), int((1 - y).sum())
    S10, S01 = np.cov(V10.T), np.cov(V01.T)     # DeLong et al. (1988), contrast (-1, 1)
    want = (S10[0, 0] + S10[1, 1] - 2 * S10[0, 1]) / m + (S01[0, 0] + S01[1, 1] - 2 * S01[0, 1]) / n
    assert delta[0] == pytest.approx(auc[1] - auc[0], abs=1e-12)
    assert var[0] == pytest.approx(want, rel=1e-10)


def test_reveal_labels():
    y = np.array([0, 1, -1, 0, 1, 0, 0, -1] * 50)
    idx, lab = reveal_labels(y, 0.25, seed=3)
    idx2, _ = reveal_labels(y, 0.25, seed=3)
    assert np.array_equal(idx, idx2) and np.array_equal(lab, y[idx])
    assert (y[idx] >= 0).all() and 40 < len(idx) < 110          # 300 evaluable nodes, a quarter of them
    everything, _ = reveal_labels(y, 1.0)
    assert len(everything) == 300
    with pytest.raises(ValueError):
        reveal_labels(y, 0.0)


# ---------------------------------------------------------------- the rule

def test_without_both_classes_the_default_is_kept():
    y, bank = toy()
    idx = np.where(y == 0)[0][:50]
    out = use_labels(bank, "noise", idx, y[idx])
    assert not out.switched and out.choice == "noise"
    assert np.array_equal(out.score, bank["noise"])
    empty = use_labels(bank, "noise", [], [])
    assert not empty.switched


def test_few_labels_never_override():
    """Below the minimum number of labeled anomalies the default stays, whatever the labels suggest."""
    y, bank = toy()
    for seed in range(10):
        idx, lab = labeled_sample(y, 3, 200, seed)
        out = use_labels(bank, "noise", idx, lab)
        assert not out.switched and np.array_equal(out.score, bank["noise"])
        assert "stack" in out.extras                       # the unguarded readings are still returned


def test_enough_labels_replace_a_poor_default():
    y, bank = toy()
    idx, lab = labeled_sample(y, 40, 600)
    out = use_labels(bank, "noise", idx, lab)
    assert out.switched and out.choice != "noise"
    assert out.candidates[0].lower > 0 and out.candidates[0].name == out.choice
    assert heldout_auc(y, out.score, idx) > 0.85 > heldout_auc(y, bank["noise"], idx) + 0.3


def test_an_upside_down_default_is_repaired():
    y, bank = toy()
    idx, lab = labeled_sample(y, 40, 600)
    out = use_labels(bank, "upside_down", idx, lab)
    assert out.switched and out.choice == "stack"
    assert heldout_auc(y, out.score, idx) > 0.85


def test_members_as_alternatives():
    """With members=True a single bank member, possibly read downward, can replace the default."""
    y, bank = toy()
    idx, lab = labeled_sample(y, 40, 600)
    out = use_labels({"upside_down": bank["upside_down"], "noise": bank["noise"]}, "noise", idx, lab,
                     members=True, stack=False)
    assert out.switched and out.choice == "-upside_down"
    assert np.array_equal(out.score, -bank["upside_down"])
    names = [c.name for c in out.candidates]
    assert "upside_down" in names and "-noise" in names and "noise" not in names


def test_a_good_default_is_kept_by_the_strict_bar():
    """At alpha = 0.05, candidates that are no better than the default must not replace it."""
    y, bank = toy()
    rng = np.random.default_rng(5)
    pool = {"good": bank["good"]}
    pool.update({f"noise{i}": rng.standard_normal(len(y)) for i in range(30)})
    switched = 0
    for seed in range(20):
        idx, lab = labeled_sample(y, 15, 300, seed)
        switched += use_labels(pool, "good", idx, lab, alpha=0.05).switched
    assert switched <= 1          # the test has level 5 percent


def test_default_bar_follows_the_out_of_fold_estimate():
    """At the default alpha = 0.5 a single alternative replaces the default exactly when its estimate is better."""
    assert LABEL_ALPHA == 0.5
    y, bank = toy()
    rng = np.random.default_rng(5)
    pool = {"weak": bank["weak"]}
    pool.update({f"noise{i}": rng.standard_normal(len(y)) for i in range(10)})
    seen = set()
    for seed in range(12):
        idx, lab = labeled_sample(y, 12, 200, seed)
        out = use_labels(pool, "weak", idx, lab)
        best = out.candidates[0]
        assert out.critical == pytest.approx(0.0, abs=1e-12) and best.lower == pytest.approx(best.delta)
        assert out.switched == (best.delta > 0)
        strict = use_labels(pool, "weak", idx, lab, alpha=0.05)
        assert strict.critical > 1.5 and (out.switched or not strict.switched)      # the strict bar never switches alone
        seen.add(out.switched)
    assert seen == {True, False}                             # both outcomes occur on this bank


def test_features_candidate():
    y, bank = toy()
    rng = np.random.default_rng(6)
    features = np.column_stack([3.0 * y + rng.standard_normal(len(y)), rng.standard_normal((len(y), 5))])
    pool = {"noise": bank["noise"], "weak": bank["weak"]}
    idx, lab = labeled_sample(y, 40, 600)
    out = use_labels(pool, "noise", idx, lab, features=features)
    assert out.switched and out.choice == "stack+features"
    assert heldout_auc(y, out.score, idx) > 0.95


def test_neighbor_means():
    x = np.array([[1.0, 0.0], [3.0, 2.0], [5.0, 4.0], [7.0, 6.0]])
    edges = np.array([[0, 1, 1], [1, 2, 0]])                 # 0-1 stored twice (both directions), 1-2 once; 3 alone
    out = neighbor_means(x, edges)
    assert out.shape == (4, 4)
    np.testing.assert_allclose(out[:, :2], [[3.0, 2.0], [3.0, 2.0], [3.0, 2.0], [0.0, 0.0]])
    np.testing.assert_allclose(out[:, 2:], [[3.0, 2.0], [3.0, 2.0], [3.0, 2.0], [0.0, 0.0]])


def neighbor_signal(n=2500, rate=0.05, seed=7):
    """Anomalies whose own features are noise and whose neighbors carry the signal."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < rate).astype(int)
    nbrs = rng.integers(0, n, size=(n, 3))
    edges = np.array([np.repeat(np.arange(n), 3), nbrs.ravel()])
    x = rng.standard_normal((n, 4))
    for a in np.where(y == 1)[0]:
        x[nbrs[a], 0] += 4.0
    return y, x, edges


def test_forest_candidate_reads_the_neighbors():
    y, x, edges = neighbor_signal()
    rng = np.random.default_rng(8)
    pool = {"noise": rng.standard_normal(len(y)), "noise2": rng.standard_normal(len(y))}
    idx, lab = labeled_sample(y, 50, 800)
    out = use_labels(pool, "noise", idx, lab, features=x, edge_index=edges)
    assert {c.name for c in out.candidates} == {"stack", "stack+features", "forest"}
    assert out.switched and out.choice == "forest" and "forest" in out.extras
    assert heldout_auc(y, out.score, idx) > 0.8 > heldout_auc(y, out.extras["stack+features"], idx)
    again = use_labels(pool, "noise", idx, lab, features=x, edge_index=edges, n_jobs=2)
    np.testing.assert_array_equal(again.score, out.score)                   # does not depend on the jobs
    # without the edges, or with forest=False, the candidate is not offered
    for kw in ({}, {"edge_index": edges, "forest": False}):
        names = {c.name for c in use_labels(pool, "noise", idx, lab, features=x, **kw).candidates}
        assert names == {"stack", "stack+features"}


def test_forest_scores_cross_validation():
    y, x, edges = neighbor_signal()
    X = np.column_stack([x, neighbor_means(x, edges)])
    idx, lab = labeled_sample(y, 40, 400)
    full, oof = forest_scores(X, idx, lab)
    assert full.shape == (len(y),) and oof.shape == (len(idx),)
    assert roc_auc_score(lab, oof) > 0.8 and 0.0 <= full.min() and full.max() <= 1.0
    _, none = forest_scores(X, idx[[0, 1, 40, 41, 42]], lab[[0, 1, 40, 41, 42]])
    assert none is None


def test_other_level_from_the_same_fits():
    """label_fraction.rule_at re-decides a result at another level; it must agree with use_labels at that level."""
    from ebgad.experiments.label_fraction import rule_at
    y, bank = toy()
    rng = np.random.default_rng(9)
    features = np.column_stack([1.0 * y + rng.standard_normal(len(y)), rng.standard_normal((len(y), 3))])
    pool = {"weak": bank["weak"], "noise": bank["noise"]}
    outcomes = set()
    for seed in range(8):
        idx, lab = labeled_sample(y, 10, 150, seed)
        loose = use_labels(pool, "weak", idx, lab, features=features)
        strict = use_labels(pool, "weak", idx, lab, features=features, alpha=0.05)
        vec, switched = rule_at(loose, 0.05, pool["weak"])
        assert switched == strict.switched
        np.testing.assert_array_equal(vec, strict.score)
        outcomes.add((loose.switched, strict.switched))
    assert len(outcomes) > 1                                  # the two bars do differ on some draws
    few = use_labels(pool, "weak", *labeled_sample(y, 2, 50))
    assert rule_at(few, 0.05, pool["weak"])[1] is False       # under the floor nothing is decided


def test_stacked_scores_cross_validation():
    y, bank = toy()
    X = np.column_stack(list(bank.values()))
    idx, lab = labeled_sample(y, 30, 300)
    full, oof = stacked_scores(X, idx, lab)
    assert full.shape == (len(y),) and oof.shape == (len(idx),)
    assert roc_auc_score(lab, oof) > 0.8
    _, none = stacked_scores(X, idx[[0, 1, 30, 31, 32]], lab[[0, 1, 30, 31, 32]])
    assert none is None                                    # two anomalies cannot fill five folds


def test_input_checks():
    y, bank = toy()
    with pytest.raises(KeyError):
        use_labels(bank, "missing", [0, 1], [0, 1])
    with pytest.raises(ValueError):
        use_labels(bank, "good", [0, 1], [0, 2])
    with pytest.raises(ValueError):
        use_labels(bank, "good", [0, 1, 2], [0, 1])


# ---------------------------------------------------------------- entry point and study script

def test_entry_point_with_labels(pipeline, tmp_path):
    res, scores, text = pipeline("sbm1500_s0", ["--label-frac", "0.5", "--label-seed", "1"])
    rep = res["labels"]
    assert rep["n_labeled"] == int(scores["labeled"].sum()) and rep["n_anomalies"] + rep["n_normal"] == rep["n_labeled"]
    assert "LABELS" in scores and "[labels]" in text
    held = rep["heldout"]
    assert held["n"] == len(scores["y"]) - rep["n_labeled"]
    assert held["with labels"]["auroc"] >= held["label-free"]["auroc"] - 0.5
    if not rep["switched"]:
        assert np.array_equal(scores["LABELS"], scores[res["selected"]])
    again, scores2, _ = pipeline("sbm1500_s0", ["--label-frac", "0.5", "--label-seed", "1"], sub="again")
    assert again["labels"]["choice"] == rep["choice"]
    np.testing.assert_allclose(scores2["LABELS"], scores["LABELS"], rtol=1e-9)
    # the label-free outputs do not depend on the label options
    _, plain, _ = pipeline("sbm1500_s0", sub="plain")
    for key in plain:
        np.testing.assert_array_equal(plain[key], scores[key])


def test_label_fraction_study_runs(pipeline, tmp_path):
    pipeline("iso600_s5", sub="dump")
    out = tmp_path / "study.json"
    env = dict(os.environ, PYTHONPATH=ROOT)
    done = subprocess.run([sys.executable, os.path.join(ROOT, "ebgad", "experiments", "label_fraction.py"),
                           str(tmp_path / "dump"), "--fracs", "0.2,0.5", "--draws", "3", "--out", str(out)],
                          capture_output=True, text=True, env=env, cwd=ROOT)
    assert done.returncode == 0, done.stderr[-2000:]
    rec = json.load(open(out))["iso600_s5"]
    assert set(rec["fracs"]) == {"0.2", "0.5"} and "rule" in rec["fracs"]["0.5"]
    assert rec["alpha"] == LABEL_ALPHA and 0.0 <= rec["fracs"]["0.5"]["below"] <= 1.0
    assert {"strict", "below_strict", "switch_strict"} <= set(rec["fracs"]["0.5"])
    table = subprocess.run([sys.executable, os.path.join(ROOT, "ebgad", "experiments", "label_table.py"), str(out)],
                           capture_output=True, text=True, env=env, cwd=ROOT)
    assert table.returncode == 0 and "the rule at the strict bar" in table.stdout, table.stderr[-2000:]


def test_label_fraction_study_with_features(tmp_path):
    """--features offers the forest and reports the plain forest that uses nothing of the package."""
    import shutil
    from conftest import FIXTURES, run_pipeline
    graph = str(tmp_path / "toy.npz")
    shutil.copy(os.path.join(FIXTURES, "iso600_s5.npz"), graph)
    run_pipeline(graph, tmp_path / "dump")
    out = tmp_path / "features.json"
    env = dict(os.environ, PYTHONPATH=ROOT)
    done = subprocess.run([sys.executable, os.path.join(ROOT, "ebgad", "experiments", "label_fraction.py"),
                           str(tmp_path / "dump"), "--fracs", "0.5", "--draws", "2", "--features",
                           "--graphs", str(tmp_path), "--out", str(out)],
                          capture_output=True, text=True, env=env, cwd=ROOT)
    assert done.returncode == 0, done.stderr[-2000:]
    rec = json.load(open(out))["toy"]
    cell = rec["fracs"]["0.5"]
    assert rec["features"] and {"forest", "plain", "+feat"} <= set(cell)
    assert cell["plain"] != cell["free"] and cell["forest"] != cell["free"]
