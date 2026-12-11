"""The selected score: EQ by default, the excess-mass pick or a named score on request."""
import numpy as np
import pytest

from ebgad.select import EQUILIBRIUM, equilibrium_score, percentile_rank, resolve_selection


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
