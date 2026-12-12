"""The selected score: EQ by default; the grid average, the excess-mass pick or a named score on request."""
import numpy as np
import pytest

from ebgad.select import (EQUILIBRIUM, GRID_AVERAGE, equilibrium_score, grid_average_score, percentile_rank,
                          resolve_selection)


def test_percentile_rank_ignores_node_order_and_handles_ties():
    s = np.array([3.0, 1.0, 1.0, np.nan, np.inf, 7.0])
    r = percentile_rank(s)
    assert r.max() == 1.0 and r.min() > 0
    assert r[1] == r[2]                                    # ties share their rank
    perm = np.array([5, 3, 0, 4, 2, 1])
    np.testing.assert_array_equal(percentile_rank(s[perm]), r[perm])


def test_equilibrium_score_is_the_mean_rank_of_energy_and_ratio():
    rng = np.random.default_rng(0)
    bank = {"J*": rng.standard_normal(50), "R": rng.standard_normal(50), "D@0.1": rng.standard_normal(50)}
    np.testing.assert_allclose(equilibrium_score(bank), 0.5 * (percentile_rank(bank["J*"]) + percentile_rank(bank["R"])))
    np.testing.assert_array_equal(equilibrium_score({"J*": bank["J*"]}), percentile_rank(bank["J*"]))
    with pytest.raises(KeyError):
        equilibrium_score({"D@0.1": bank["D@0.1"]})


def test_resolve_selection():
    bank = {"J*": np.zeros(3), "R": np.zeros(3), EQUILIBRIUM: np.zeros(3)}
    assert resolve_selection("equilibrium", bank, "R") == EQUILIBRIUM
    assert resolve_selection("excess", bank, "R") == "R"
    assert resolve_selection("J*", bank, "R") == "J*"
    with pytest.raises(ValueError):
        resolve_selection("excess", bank, None)
    with pytest.raises(ValueError):
        resolve_selection("no such score", bank, "R")


def test_default_selection_in_the_pipeline(pipeline):
    res, scores, text = pipeline("iso600_s5")
    assert res["selected"] == EQUILIBRIUM and res["selection"]["rule"] == "equilibrium"
    np.testing.assert_allclose(scores[EQUILIBRIUM], 0.5 * (percentile_rank(scores["J*"]) + percentile_rank(scores["R"])))
    assert EQUILIBRIUM in res["metrics"] and "selected EQ" in text


def test_other_selections_in_the_pipeline(pipeline):
    res, scores, _ = pipeline("sbm1500_s0", ["--select", "excess"], sub="excess")
    assert res["selected"] == res["selection"]["excess_pick"] == "DR@0.5"       # the pick of the excess-mass rule
    default, _, _ = pipeline("sbm1500_s0", sub="default")
    assert default["selection"]["excess_pick"] == "DR@0.5"                       # still reported as a diagnostic
    # on this graph the excess-mass pick ranks the anomalies the wrong way and EQ does not
    assert res["metrics"]["DR@0.5"]["auroc"] < 20 < 80 < default["metrics"][EQUILIBRIUM]["auroc"]
    named, _, _ = pipeline("sbm1500_s0", ["--select", "SCAN-E"], sub="named")
    assert named["selected"] == "SCAN-E"
    with pytest.raises(ValueError):
        pipeline("sbm1500_s0", ["--select", "nothing"], sub="bad")


def test_grid_average_score():
    rng = np.random.default_rng(1)
    bank = {k: rng.standard_normal(40) for k in ("J*", "R", "P", "J*@g0.5", "R@g0.5", "P@g0.5", "J*@g2", "D@0.1")}
    keys = ["J*", "R", "J*@g0.5", "R@g0.5", "J*@g2"]                       # J* and R of every bandwidth, nothing else
    np.testing.assert_allclose(grid_average_score(bank), np.mean([percentile_rank(bank[k]) for k in keys], axis=0))
    assert grid_average_score({"J*": bank["J*"], "R": bank["R"]}) is None   # a single bandwidth
    assert resolve_selection("grid", {**bank, GRID_AVERAGE: bank["P"]}, None) == GRID_AVERAGE
    assert resolve_selection("grid", {"J*": bank["J*"], EQUILIBRIUM: bank["R"]}, None) == EQUILIBRIUM


def test_bank_holds_the_other_bandwidths(pipeline):
    """J*, R and P of the bandwidths the likelihood did not choose join the bank; the default does not change."""
    res, scores, _ = pipeline("sbm1500_s0", sub="default")
    others = [g for g in res["gammas"] if g != res["gamma"]]
    assert len(others) == 2 and res["grid_bank"]
    for g in others:
        assert "J*@g%g" % g in scores and "J*@g%g" % g in res["metrics"]
    assert not any(k.endswith("@g%g" % res["gamma"]) for k in scores)        # the chosen one is J*, R, P themselves
    assert set(res["grid_bank"]) == {k for k in scores if "@g" in k}
    np.testing.assert_allclose(scores[EQUILIBRIUM], 0.5 * (percentile_rank(scores["J*"]) + percentile_rank(scores["R"])))
    assert res["selected"] == EQUILIBRIUM and GRID_AVERAGE in res["metrics"]
    # a run at one of the other bandwidths gives exactly those scores
    g = others[0]
    single, single_scores, _ = pipeline("sbm1500_s0", ["--gammas", "%g" % g], sub="single")
    np.testing.assert_allclose(single_scores["J*"], scores["J*@g%g" % g], rtol=1e-9)
    assert single["grid_bank"] == [] and GRID_AVERAGE not in single_scores
    assert pipeline("sbm1500_s0", ["--gammas", "%g" % g, "--select", "grid"], sub="single_grid")[0]["selected"] == EQUILIBRIUM


def test_grid_selection_in_the_pipeline(pipeline):
    res, scores, text = pipeline("sbm1500_s0", ["--select", "grid"], sub="grid")
    default, default_scores, _ = pipeline("sbm1500_s0", sub="default")
    assert res["selected"] == GRID_AVERAGE and "selected EQ-G" in text
    for key in default_scores:                                              # the option changes the selection only
        np.testing.assert_array_equal(default_scores[key], scores[key])
    assert res["metrics"][GRID_AVERAGE]["auroc"] == default["metrics"][GRID_AVERAGE]["auroc"]
