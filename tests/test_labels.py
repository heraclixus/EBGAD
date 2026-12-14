"""Partial labels: the AUROC machinery, the override rule, and the entry-point option."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from conftest import ROOT

from ebgad.labels import (LABEL_ALPHA, LABEL_REACH, LabelField, auc_components, forest_scores, label_reach,
                          label_splits, neighbor_means, normalized_adjacency, paired_auc_difference, reveal_labels,
                          stacked_scores, use_labels)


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


# ---------------------------------------------------------------- the label field

def clustered_anomalies(n=1500, blocks=30, seed=11):
    """Anomalies fill two communities of a graph (four links inside the community, one anywhere); nothing else tells them apart."""
    rng = np.random.default_rng(seed)
    block = rng.integers(0, blocks, n)
    members = [np.where(block == b)[0] for b in range(blocks)]
    y = (block < 2).astype(int)
    dst = np.concatenate([np.append(rng.choice(members[block[i]], 4), rng.integers(0, n)) for i in range(n)])
    return y, np.array([np.repeat(np.arange(n), 5), dst])


def test_label_field_is_the_template_of_the_labels():
    y, edges = clustered_anomalies(n=300, blocks=6)
    n = len(y)
    idx, lab = labeled_sample(y, 20, 60)
    lf = LabelField(edges, n, idx, lab, label_splits(lab, 5, 0), bandwidths=(0.5,))
    S = normalized_adjacency(edges, n).toarray()
    np.testing.assert_allclose(S, S.T)
    T = 0.25 * np.linalg.inv(0.25 * np.eye(n) + np.eye(n) - S)          # gamma^2 (gamma^2 I + L)^-1, gamma = 0.5
    va, vn = np.zeros(n), np.zeros(n)
    va[idx[lab == 1]], vn[idx[lab == 0]] = 1.0, 1.0
    np.testing.assert_allclose(lf.fields[0, 0].sum(axis=0), T @ va, atol=1e-5)     # the folds add up to all labels
    np.testing.assert_allclose(lf.fields[0, 1].sum(axis=0), T @ vn, atol=1e-5)
    K = lf.columns()
    assert K.shape == (n, 3) and K.min() > -0.5 and K.max() <= 0.5                 # centered ranks
    za, zn = T @ va, T @ vn
    for col, v in zip(K.T, (za, zn, za / (za + zn))):
        assert np.corrcoef(col, np.argsort(np.argsort(v)))[0, 1] > 0.999
    np.testing.assert_array_equal(lf.columns(rows=idx[:7]), K[idx[:7]])


def test_label_field_never_sees_a_node_own_label():
    y, edges = clustered_anomalies()
    idx, lab = labeled_sample(y, 30, 300)
    splits = label_splits(lab, 5, 0)
    lf = LabelField(edges, len(y), idx, lab, splits)
    K, N = lf.design(), lf.nested()
    assert K.shape == (len(y), 12) and N.shape == (5, len(idx), 12)
    held = splits[2][1]
    flipped = lab.copy()
    flipped[held] = 1 - flipped[held]                        # every label of fold 2 turned around, same folds
    lf2 = LabelField(edges, len(y), idx, flipped, splits)
    K2, N2 = lf2.design(), lf2.nested()
    np.testing.assert_array_equal(K2[idx[held]], K[idx[held]])                     # their own rows do not move
    assert not np.array_equal(K2[idx[splits[0][1]]], K[idx[splits[0][1]]])         # the other labeled rows do,
    unlabeled = np.setdiff1d(np.arange(len(y)), idx)
    assert not np.array_equal(K2[unlabeled], K[unlabeled])                         # and so do the unlabeled ones
    np.testing.assert_array_equal(N2[2], N[2])               # the fit that holds out fold 2 trains on rows without its labels
    for other in (0, 1, 3, 4):                               # and a training row never holds its own label
        np.testing.assert_array_equal(N2[other][held], N[other][held])
    rows = splits[4][1]
    np.testing.assert_array_equal(N[1][rows], lf.columns((1, 4), idx[rows]))
    np.testing.assert_array_equal(K[idx[rows]], lf.columns((4,), idx[rows]))
    np.testing.assert_array_equal(K[unlabeled], lf.columns(rows=unlabeled))


def test_out_of_fold_fits_train_on_the_nested_rows():
    from sklearn.ensemble import RandomForestClassifier
    from ebgad.labels import _fit_logistic
    y, edges = clustered_anomalies()
    rng = np.random.default_rng(13)
    X0 = rng.standard_normal((len(y), 2))
    idx, lab = labeled_sample(y, 30, 300)
    splits = label_splits(lab, 5, 0)
    lf = LabelField(edges, len(y), idx, lab, splits)
    X, N = np.column_stack([X0, lf.design()]), lf.nested()
    full, oof = stacked_scores(X, idx, lab, nested=N)
    f_full, f_oof = forest_scores(X, idx, lab, nested=N)
    expect, f_expect = np.zeros(len(idx)), np.zeros(len(idx))
    for f, (train, held) in enumerate(splits):
        Xtr = np.column_stack([X0[idx[train]], N[f][train]])
        expect[held] = _fit_logistic(Xtr, lab[train]).decision_function(X[idx[held]])
        f_expect[held] = RandomForestClassifier(random_state=0).fit(Xtr, lab[train]).predict_proba(X[idx[held]])[:, 1]
    np.testing.assert_allclose(oof, expect, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(f_oof, f_expect, rtol=1e-9, atol=1e-12)
    plain_full, plain_oof = stacked_scores(X, idx, lab)
    np.testing.assert_array_equal(plain_full, full)          # the fit on every labeled node is the same,
    assert not np.allclose(plain_oof, oof)                   # the out-of-fold fits are not
    assert roc_auc_score(lab, oof) > 0.9
    assert stacked_scores(X, idx, lab, out_of_fold=False)[1] is None
    assert forest_scores(X, idx, lab, out_of_fold=False)[1] is None


def test_label_field_in_the_rule():
    y, edges = clustered_anomalies()
    rng = np.random.default_rng(12)
    pool = {"noise": rng.standard_normal(len(y)), "noise2": rng.standard_normal(len(y))}
    x = rng.standard_normal((len(y), 3))
    idx, lab = labeled_sample(y, 30, 300)
    out = use_labels(pool, "noise", idx, lab, features=x, edge_index=edges, label_field=True)
    assert out.label_field and out.as_dict()["label_field"] and out.switched
    assert heldout_auc(y, out.score, idx) > 0.9
    off = use_labels(pool, "noise", idx, lab, features=x, edge_index=edges)           # an option: off unless asked for
    assert not off.label_field and off.reach is None
    assert max(heldout_auc(y, off.extras[tag], idx) for tag in ("stack", "stack+features", "forest")) < 0.65
    # without node features the stack gets it as well
    assert not use_labels(pool, "noise", idx, lab, edge_index=edges).label_field
    asked = use_labels(pool, "noise", idx, lab, edge_index=edges, label_field=True)
    assert asked.label_field and asked.switched and asked.choice == "stack"
    assert heldout_auc(y, asked.score, idx) > 0.9
    assert not use_labels(pool, "noise", idx, lab, features=x, label_field=True).label_field   # no edges, no field
    # one labeled anomaly cannot be left out of its own column: no field, and nothing is decided
    few = use_labels(pool, "noise", *labeled_sample(y, 1, 50), features=x, edge_index=edges, label_field=True)
    assert not few.label_field and not few.switched
    # under the floor the field is in the unguarded readings and nothing is compared
    some = use_labels(pool, "noise", *labeled_sample(y, 3, 50), features=x, edge_index=edges, label_field=True)
    assert some.label_field and not some.switched and not some.candidates and "forest" in some.extras


def test_label_field_needs_labels_that_reach():
    """Labels from one part of the graph only: the field would be empty where it is applied, so it is left out."""
    y, edges = clustered_anomalies()
    n = len(y)
    y2, edges2 = np.concatenate([y, y]), np.column_stack([edges, edges + n])      # a second copy, not linked to the first
    rng = np.random.default_rng(14)
    pool = {"noise": rng.standard_normal(2 * n), "noise2": rng.standard_normal(2 * n)}
    x = rng.standard_normal((2 * n, 3))
    idx, lab = labeled_sample(y, 30, 300)                                          # labels in the first copy only
    q = label_reach(edges2, 2 * n, idx, label_splits(lab, 5, 0))
    assert q[0] > 0.5 and q[1] < 0.05
    out = use_labels(pool, "noise", idx, lab, features=x, edge_index=edges2, label_field=True)
    assert not out.label_field and out.reach == pytest.approx(q) and out.as_dict()["reach"] == pytest.approx(list(q))
    assert use_labels(pool, "noise", idx, lab, features=x, edge_index=edges2, label_field=True, field_reach=None).label_field
    # labels drawn from both copies reach both: the field is used
    idx2, lab2 = labeled_sample(y2, 60, 600)
    both = use_labels(pool, "noise", idx2, lab2, features=x, edge_index=edges2, label_field=True)
    assert both.label_field and both.reach[0] - both.reach[1] <= LABEL_REACH
    # brute force on a small graph: two triangles and a pair; one triangle and the pair hold the labels
    e = np.array([[0, 1, 2, 3, 4, 5, 6], [1, 2, 0, 4, 5, 3, 7]])
    splits = [(np.array([1, 2]), np.array([0])), (np.array([0, 2]), np.array([1])), (np.array([0, 1]), np.array([2]))]
    q_u, q_l = label_reach(e, 8, np.array([0, 1, 6]), splits)
    assert q_u == pytest.approx(3 / 5)             # of the unlabeled 2, 3, 4, 5, 7 the second triangle is not reached
    assert q_l == pytest.approx(1 / 3)             # node 6 has no labeled node of another fold in its component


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


# ---------------------------------------------------------------- the label field as of each node's period

def test_as_of_field_holds_only_earlier_labels():
    y, edges = clustered_anomalies(n=300, blocks=6)
    n = len(y)
    rng = np.random.default_rng(21)
    t = rng.integers(0, 5, n).astype(float)
    idx, lab = labeled_sample(y, 20, 60)
    splits = label_splits(lab, 5, 0)
    lf = LabelField(edges, n, idx, lab, splits, bandwidths=(0.5,), times=t)
    assert lf.as_of
    S = normalized_adjacency(edges, n).toarray()
    T = 0.25 * np.linalg.inv(0.25 * np.eye(n) + np.eye(n) - S)
    earlier = (t[idx][None, :] < t[:, None]).astype(float)                 # [node, labeled node]: labeled before the node
    for c, cls in ((0, 1), (1, 0)):
        expect = (T[:, idx[lab == cls]] * earlier[:, lab == cls]).sum(axis=1)
        np.testing.assert_allclose(lf.fields[0, c].sum(axis=0), expect, atol=1e-5)
    assert np.all(lf.fields[:, :, :, t == 0] == 0.0)                       # nothing is earlier than the first period
    # every row leaves out a node's own label by construction; the folds are left out as asked
    np.testing.assert_array_equal(lf.design(), lf.columns())
    H, N = lf.heldout(), lf.nested()
    for f, (_, held) in enumerate(splits):
        np.testing.assert_array_equal(H[held], lf.columns((f,), idx[held]))
        np.testing.assert_array_equal(N[f], lf.columns((f,), idx))
    # a label changes no row of a node of its own period or of an earlier one
    last = t[idx] == t[idx].max()
    flipped = lab.copy()
    flipped[last] = 1 - flipped[last]
    lf2 = LabelField(edges, n, idx, flipped, splits, bandwidths=(0.5,), times=t)
    not_later = t <= t[idx].max()
    np.testing.assert_array_equal(lf2.fields[..., not_later], lf.fields[..., not_later])
    assert not np.array_equal(lf2.fields[..., ~not_later], lf.fields[..., ~not_later]) or not (~not_later).any()
    # when every labeled node is earlier than every other node, those nodes see the plain field of all labels
    late = np.ones(n)
    late[idx] = 0.0
    plain = LabelField(edges, n, idx, lab, splits, bandwidths=(0.5,))
    assert not plain.as_of
    unlabeled = np.setdiff1d(np.arange(n), idx)
    np.testing.assert_allclose(LabelField(edges, n, idx, lab, splits, bandwidths=(0.5,), times=late).fields.sum(axis=2)[..., unlabeled],
                               plain.fields.sum(axis=2)[..., unlabeled], atol=1e-5)
    np.testing.assert_array_equal(plain.heldout(), plain.design()[idx])    # without times the two are the same rows
    with pytest.raises(ValueError):
        LabelField(edges, n, idx, lab, splits, times=t[:-1])
    with pytest.raises(ValueError):
        LabelField(edges, n, idx, lab, splits, times=np.arange(n, dtype=float) * np.where(np.arange(n) == 3, np.nan, 1.0))


def test_out_of_fold_fits_predict_from_the_heldout_rows():
    from sklearn.ensemble import RandomForestClassifier
    from ebgad.labels import _fit_logistic
    y, edges = clustered_anomalies()
    rng = np.random.default_rng(22)
    X0 = rng.standard_normal((len(y), 2))
    t = rng.integers(0, 6, len(y)).astype(float)
    idx, lab = labeled_sample(y, 30, 300)
    splits = label_splits(lab, 5, 0)
    lf = LabelField(edges, len(y), idx, lab, splits, times=t)
    X, N, H = np.column_stack([X0, lf.design()]), lf.nested(), lf.heldout()
    full, oof = stacked_scores(X, idx, lab, nested=N, held=H)
    f_full, f_oof = forest_scores(X, idx, lab, nested=N, held=H)
    expect, f_expect = np.zeros(len(idx)), np.zeros(len(idx))
    for f, (train, held) in enumerate(splits):
        Xtr = np.column_stack([X0[idx[train]], N[f][train]])
        Xho = np.column_stack([X0[idx[held]], H[held]])
        expect[held] = _fit_logistic(Xtr, lab[train]).decision_function(Xho)
        f_expect[held] = RandomForestClassifier(random_state=0).fit(Xtr, lab[train]).predict_proba(Xho)[:, 1]
    np.testing.assert_allclose(oof, expect, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(f_oof, f_expect, rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(stacked_scores(X, idx, lab, nested=N)[0], full)      # the fit on every labeled node is the same
    assert not np.allclose(stacked_scores(X, idx, lab, nested=N)[1], oof)


def test_node_times_in_the_rule():
    y, edges = clustered_anomalies()
    n = len(y)
    rng = np.random.default_rng(23)
    pool = {"noise": rng.standard_normal(n), "noise2": rng.standard_normal(n)}
    x = rng.standard_normal((n, 3))
    idx, lab = labeled_sample(y, 30, 300)
    t = np.full(n, 6.0)
    t[idx] = rng.integers(0, 6, len(idx))                    # the labeled nodes are older than the nodes to be scored
    out = use_labels(pool, "noise", idx, lab, features=x, edge_index=edges, label_field=True, node_times=t)
    assert out.label_field and out.as_of and out.as_dict()["as_of"] and out.switched
    assert heldout_auc(y, out.score, idx) > 0.9
    plain = use_labels(pool, "noise", idx, lab, features=x, edge_index=edges, label_field=True)
    assert plain.label_field and not plain.as_of and not np.array_equal(plain.score, out.score)
    # the times do nothing by themselves: the field is still an option
    assert not use_labels(pool, "noise", idx, lab, features=x, edge_index=edges, node_times=t).label_field
    # every node of one period: no label is earlier than any node, the field is empty and left out
    same = use_labels(pool, "noise", idx, lab, features=x, edge_index=edges, label_field=True, node_times=np.zeros(n))
    off = use_labels(pool, "noise", idx, lab, features=x, edge_index=edges)
    assert not same.label_field and not same.as_of and same.reach is not None
    np.testing.assert_array_equal(same.score, off.score)
    # raw timestamps are refused: periods are asked for
    with pytest.raises(ValueError, match="periods"):
        use_labels(pool, "noise", idx, lab, features=x, edge_index=edges, label_field=True, node_times=np.arange(n))


def test_entry_point_label_times(pipeline, tmp_path):
    times = tmp_path / "times.npy"
    np.save(times, np.arange(1500) % 6)
    args = ["--label-frac", "0.5", "--label-seed", "1"]
    res, _, text = pipeline("sbm1500_s0", args + ["--label-times", str(times)], sub="times")
    assert res["labels"]["label_field"] and res["labels"]["as_of"] and "as of each node" in text
    plain, _, _ = pipeline("sbm1500_s0", args + ["--label-field"], sub="plain_field")
    assert plain["labels"]["label_field"] and not plain["labels"]["as_of"]


def test_entry_point_label_field_option(pipeline):
    args = ["--label-frac", "0.5", "--label-seed", "1"]
    on, _, text = pipeline("sbm1500_s0", args + ["--label-field"], sub="on")
    assert on["labels"]["label_field"] and "label field" in text
    both, _, _ = pipeline("sbm1500_s0", args + ["--label-features", "--label-field"], sub="both")
    assert both["labels"]["label_field"]
    features_only, _, _ = pipeline("sbm1500_s0", args + ["--label-features"], sub="features")
    assert not features_only["labels"]["label_field"]         # the field is an option, also with the node features
    plain, _, _ = pipeline("sbm1500_s0", args, sub="plain")
    assert not plain["labels"]["label_field"]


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
    assert "label_field" not in rec                           # the label field is an option of the study as well
    again = subprocess.run([sys.executable, os.path.join(ROOT, "ebgad", "experiments", "label_fraction.py"),
                            str(tmp_path / "dump"), "--fracs", "0.5", "--draws", "2", "--features", "--field",
                            "--graphs", str(tmp_path), "--out", str(tmp_path / "features_field.json")],
                           capture_output=True, text=True, env=env, cwd=ROOT)
    assert again.returncode == 0, again.stderr[-2000:]
    with_field = json.load(open(tmp_path / "features_field.json"))["toy"]
    assert with_field["label_field"] and with_field["fracs"]["0.5"]["plain"] == cell["plain"]
    assert with_field["fracs"]["0.5"]["forest"] != cell["forest"]
    # --field without --features: the stack sees the label field and no model sees the node features
    third = subprocess.run([sys.executable, os.path.join(ROOT, "ebgad", "experiments", "label_fraction.py"),
                            str(tmp_path / "dump"), "--fracs", "0.5", "--draws", "2", "--field",
                            "--graphs", str(tmp_path), "--out", str(tmp_path / "rule_field.json")],
                           capture_output=True, text=True, env=env, cwd=ROOT)
    assert third.returncode == 0, third.stderr[-2000:]
    only_field = json.load(open(tmp_path / "rule_field.json"))["toy"]
    assert only_field["label_field"] and not only_field["features"]
    assert only_field["fracs"]["0.5"]["plain"] == only_field["fracs"]["0.5"]["free"]      # no plain forest without features
    table = subprocess.run([sys.executable, os.path.join(ROOT, "ebgad", "experiments", "label_table.py"), str(out),
                            "--features", str(out), "--field", str(tmp_path / "rule_field.json"),
                            "--features-field", str(tmp_path / "features_field.json")],
                           capture_output=True, text=True, env=env, cwd=ROOT)
    assert table.returncode == 0, table.stderr[-2000:]
    assert "the rule with the node features and the label field" in table.stdout
    assert table.stdout.count("What the label field adds") == 2
