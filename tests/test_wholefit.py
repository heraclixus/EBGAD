"""Truncated spectra: the fit by the likelihood of the whole spectrum, and its ingredients."""
import os

import numpy as np
import pytest
import torch

import ebgad.prep as prep
from conftest import FIXTURES
from ebgad.wholefit import (csr_of, fit_whole, lanczos_quadrature, solve_template, whole_likelihood,
                            whole_spectrum_terms)


def fixture(name="sbm1500_s0"):
    z = np.load(os.path.join(FIXTURES, name + ".npz"))
    ei = torch.from_numpy(z["edge_index"])
    x = prep.preprocess_features(torch.from_numpy(z["x"]), ei)
    return x, ei, x.shape[0]


def test_solved_template_is_the_spectral_one():
    """(gamma^2 I + L)^-1 x by conjugate gradients equals V diag(1 / (gamma^2 + lam)) V^T x of a full spectrum."""
    x, ei, n = fixture("iso600_s5")
    spec = prep.compute_spectrum(x, ei, n)
    xn = x.double().numpy()
    assert len(spec.edgeless) > 0                    # this graph has nodes without edges, where the builders differ
    for gamma in (0.2, 1.0):
        with np.errstate(all="ignore"):              # spurious floating-point flags of some BLAS builds
            want = spec.V @ ((spec.V.T @ xn) / (gamma ** 2 + spec.lam)[:, None])
        got, iterations, residual = solve_template(csr_of(spec), xn, gamma)
        assert residual < 1e-9 and iterations < 500
        np.testing.assert_allclose(got, want, atol=1e-7 * np.abs(want).max())


def test_quadrature_matches_the_exact_log_determinant():
    """Sums over the modes that were not computed, against the eigenvalues of the full spectrum."""
    x, ei, n = fixture()
    spec = prep.compute_spectrum(x, ei, n)
    kc = 100
    nodes, weights = lanczos_quadrature(csr_of(spec), spec.V[:, :kc])
    rest = spec.lam[kc:]
    assert weights.sum() == pytest.approx(n - kc, rel=1e-12)
    assert (weights * nodes).sum() == pytest.approx(rest.sum(), rel=5e-3)
    for a, b in ((0.0, 1.0), (0.5, 0.5), (9.0, 1.0), (1.0, 0.0)):
        exact = np.log(a + b * rest).sum()
        estimate = (weights * np.log(a + b * nodes)).sum()
        assert abs(estimate - exact) < 2e-3 * (n - kc), (a, b)          # per mode; the terms differ by far more
    again = lanczos_quadrature(csr_of(spec), spec.V[:, :kc])
    np.testing.assert_array_equal(again[0], nodes)                       # fixed seed


def test_whole_likelihood_is_the_sum_over_all_modes():
    """With the exact log-determinant in place of the quadrature, the likelihood is the full-spectrum one."""
    x, ei, n = fixture()
    spec = prep.compute_spectrum(x, ei, n)
    xn, gamma, kc, d = x.double().numpy(), 1.0, 100, x.shape[1]
    delta = xn - spec.V @ ((spec.V.T @ xn) / (gamma ** 2 + spec.lam)[:, None])
    S = ((spec.V.T @ delta) ** 2).sum(axis=1)
    modeled = np.arange(n) >= spec.n_null
    cut = prep.Spectrum(spec.lam[:kc], spec.V[:, :kc], spec.L_sparse, spec.graph, kc, True, spec.n_null,
                        edgeless=spec.edgeless)
    ws = whole_spectrum_terms(cut, xn, gamma)
    ws.nodes, ws.weights = spec.lam[kc:], np.ones(n - kc)               # exact in place of the estimate
    for rho, kappa in ((1.0, 0.5), (0.3, 2.0), (0.0, 1.0)):
        q = rho * (kappa ** 2 + spec.lam) + 1.0 - rho
        want = (-0.5 * (S[modeled] * q[modeled]).sum() + 0.5 * d * np.log(q[modeled]).sum()
                - 0.5 * modeled.sum() * d * np.log(2 * np.pi))
        got = whole_likelihood(ws, spec.lam[spec.n_null:kc], d, rho, kappa)
        assert got == pytest.approx(want, rel=1e-9)
    best = fit_whole(ws, spec.lam[spec.n_null:kc], d, [0.0, 0.5, 1.0, 2.0, 3.0, 5.0])
    assert best["q"].shape == (kc - spec.n_null,) and 0.0 <= best["rho"] <= 1.0


def test_truncated_run_gets_the_fit_of_the_full_spectrum(pipeline):
    full, _, _ = pipeline("sbm1500_s0", sub="full")
    cut, scores, text = pipeline("sbm1500_s0", ["--k", "100"], sub="whole")
    modes, scores_m, _ = pipeline("sbm1500_s0", ["--k", "100", "--fit", "modes"], sub="modes")
    assert full["fit"] == "modes" and cut["fit"] == "whole" and modes["fit"] == "modes"
    assert "likelihood over the whole spectrum" in text
    # the whole-spectrum fit of 100 modes is the fit of all 1,499; the fit on the 100 modes is another one
    assert cut["gamma"] == full["gamma"] and cut["kappa"] == full["kappa"]
    assert cut["rho"] == pytest.approx(full["rho"], abs=0.02)
    assert (modes["kappa"], round(modes["rho"], 1)) != (full["kappa"], round(full["rho"], 1))
    for a, b in zip(cut["gamma_profile"], full["gamma_profile"]):
        assert a["basis"] == "whole" and a["kappa"] == b["kappa"] and a["rho"] == pytest.approx(b["rho"], abs=0.02)
        assert a["ml"] == pytest.approx(b["ml"], rel=5e-3)
        assert set(a["modes_fit"]) == {"rho", "kappa", "ml"}
    # only the fit differs between the two truncated runs: same modes, same residual field
    assert cut["k"] == modes["k"] == 99 and sorted(scores) == sorted(scores_m)


def test_whole_fit_is_not_used_where_it_does_not_apply(pipeline):
    """A full spectrum, another template, or modeled nullspace modes leave the fit to the computed modes."""
    unit, _, _ = pipeline("sbm1500_s0", ["--k", "100", "--template", "low_unit", "--gammas", "0.5,1"], sub="unit")
    legacy, _, _ = pipeline("sbm1500_s0", ["--k", "100", "--subspace", "legacy"], sub="legacy")
    assert unit["fit"] == "modes" and legacy["fit"] == "modes"
