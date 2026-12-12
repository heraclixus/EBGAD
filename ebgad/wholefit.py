"""The fit of a run with a truncated spectrum, by the likelihood of the whole spectrum.

Above 20,000 nodes only the lowest eigenpairs of the Laplacian are computed (``prep.auto_truncation``). The
marginal likelihood that fits (rho, kappa) and chooses the bandwidth is a sum over all modeled modes,

    ml = -1/2 sum_j S_j q_j + d/2 sum_j log q_j - (n_modeled d / 2) log(2 pi),     q_j = a + b lam_j,
    a = rho kappa^2 + 1 - rho,   b = rho,

and evaluating it on the computed modes only gives another fit (on T-Finance kappa = 0 where the full spectrum
gives 0.5). Because q is affine in lam, both sums can be had for all modes without more eigenvectors:

  * sum_j S_j q_j = a (||delta||^2 - ||V_null^T delta||^2) + b trace(delta^T L delta), one sparse product. Here
    delta = x - (gamma^2 I + L)^-1 x is the residual of the model's template on every mode, obtained by
    conjugate gradients (the template built from the computed modes is only its low-rank part);
  * sum_j log q_j is exact on the computed modes; on the others it is estimated by stochastic Lanczos
    quadrature restricted to their complement (``lanczos_quadrature``). The quadrature depends on the graph
    only, so it is computed once, cached next to the spectrum, and serves every (rho, kappa) and bandwidth.

Only the fit changes: the scores keep the residual field and the modes of ``prep.prepare``. On a run with a full
spectrum the two likelihoods are the same sum, and this module is not used.

Checked against full spectra (T-Finance, 39,357 nodes: the log-determinant of the 38,857 uncomputed modes to
1e-5 per mode, and the same (gamma, rho, kappa) as the full run; tests/test_wholefit.py does this on a small
graph).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

PROBES = 30        # random sign vectors of the quadrature
STEPS = 80         # Lanczos steps per vector
REORTH_BYTES = 3e9 # full reorthogonalization while the Krylov basis (n x STEPS doubles) stays below this


@dataclass
class WholeSpectrum:
    a0: float               # ||delta||^2 outside the nullspace, delta the residual of the exact template
    a1: float               # trace(delta^T L delta)
    nodes: np.ndarray       # quadrature nodes (eigenvalue estimates) of the uncomputed modes
    weights: np.ndarray     # their weights; they sum to the number of uncomputed modes
    n_modeled: int          # number of modes outside the nullspace


def laplacian_csr(L_sparse):
    """The sparse torch Laplacian as a scipy CSR matrix (float64)."""
    import scipy.sparse as sp
    t = L_sparse.coalesce()
    idx = t.indices().numpy()
    return sp.csr_matrix((t.values().numpy().astype(np.float64), (idx[0], idx[1])), shape=tuple(t.shape))


def solve_template(L, x: np.ndarray, gamma: float, tol: float = 1e-10, max_iter: int = 2000):
    """All columns of (gamma^2 I + L) M = X by conjugate gradients.

    The matrix is symmetric positive definite with condition number at most (gamma^2 + 2) / gamma^2.
    Returns (M, iterations, largest relative residual over the columns).
    """
    g2 = float(gamma) ** 2
    matvec = lambda Z: g2 * Z + L @ Z
    M = x / (g2 + 1.0)                    # exact where L acts as the identity; a good start elsewhere
    R = x - matvec(M)
    P = R.copy()
    rs = (R * R).sum(axis=0)
    norm = np.sqrt((x * x).sum(axis=0)) + 1e-300
    it = 0
    for it in range(1, max_iter + 1):
        AP = matvec(P)
        alpha = rs / np.maximum((P * AP).sum(axis=0), 1e-300)
        M += P * alpha
        R -= AP * alpha
        rs_new = (R * R).sum(axis=0)
        if np.all(np.sqrt(rs_new) <= tol * norm):
            rs = rs_new
            break
        P = R + P * (rs_new / np.maximum(rs, 1e-300))
        rs = rs_new
    return M, it, float(np.max(np.sqrt(rs) / norm))


def lanczos_quadrature(L, V: np.ndarray, probes: int = PROBES, steps: int = STEPS, seed: int = 0):
    """Nodes theta and weights w with sum_k w_k f(theta_k) ~ sum of f(lam_j) over the modes not spanned by V.

    Each random sign vector is projected off the computed modes, and Lanczos runs on L inside that complement
    (the computed modes are projected out again at every step). The weights are rescaled so that they sum to
    the exact number of uncomputed modes.
    """
    from scipy.linalg import eigh_tridiagonal
    n, kc = V.shape
    if n - kc <= 0:
        return np.zeros(0), np.zeros(0)
    rng = np.random.default_rng(seed)
    reorth = n * steps * 8 <= REORTH_BYTES
    nodes, weights = [], []
    for _ in range(probes):
        z = rng.choice([-1.0, 1.0], size=n)
        z -= V @ (V.T @ z)
        nz2 = float(z @ z)
        if nz2 <= 1e-12 * n:
            continue
        v, v_prev, beta = z / np.sqrt(nz2), np.zeros(n), 0.0
        alphas, betas = [], []
        if reorth:
            basis = np.empty((n, steps), order="F")
            basis[:, 0] = v
        for s in range(steps):
            w = L @ v - beta * v_prev
            alpha = float(w @ v)
            w -= alpha * v
            w -= V @ (V.T @ w)
            if reorth:
                B = basis[:, :s + 1]
                w -= B @ (B.T @ w)
            beta = float(np.linalg.norm(w))
            alphas.append(alpha)
            if beta < 1e-10 or s == steps - 1:
                break
            betas.append(beta)
            v_prev, v = v, w / beta
            if reorth:
                basis[:, s + 1] = v
        theta, U = eigh_tridiagonal(np.array(alphas), np.array(betas))
        nodes.append(theta)
        weights.append(nz2 * U[0] ** 2)
    if not nodes:
        return np.zeros(0), np.zeros(0)
    nodes, weights = np.concatenate(nodes), np.concatenate(weights)
    return nodes, weights * (n - kc) / weights.sum()


def spectrum_quadrature(spec, verbose: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """The quadrature of a truncated spectrum: from the object, from the file next to the cached spectrum, or new."""
    cached = getattr(spec, "quadrature", None)
    if cached is not None:
        return cached
    path = spec.cache_path[:-len(".npz")] + f"_quad{PROBES}x{STEPS}.npz" if getattr(spec, "cache_path", None) else None
    if path and os.path.exists(path):
        z = np.load(path)
        spec.quadrature = (z["nodes"], z["weights"])
        return spec.quadrature
    if verbose:
        print(f"  Lanczos quadrature of the {spec.V.shape[0] - spec.V.shape[1]:,} uncomputed modes "
              f"({PROBES} vectors, {STEPS} steps)", flush=True)
    spec.quadrature = lanczos_quadrature(csr_of(spec), spec.V)
    if path:
        np.savez(path, nodes=spec.quadrature[0], weights=spec.quadrature[1])
    return spec.quadrature


def csr_of(spec):
    """The Laplacian whose eigenpairs ``spec`` holds, as a sparse matrix.

    That is ``spec.L_sparse``, except that a node without any edge has 1 on the diagonal when the eigenpairs came
    from the dense matrix of the input graph (``spec.edgeless``), where the sparse builder writes 0.
    """
    if getattr(spec, "L_csr", None) is None:
        L = laplacian_csr(spec.L_sparse)
        lonely = getattr(spec, "edgeless", None)
        if lonely is not None and len(lonely):
            import scipy.sparse as sp
            fix = np.zeros(L.shape[0])
            fix[lonely] = 1.0 - L.diagonal()[lonely]
            L = (L + sp.diags(fix)).tocsr()
        spec.L_csr = L
    return spec.L_csr


def whole_spectrum_terms(spec, x: np.ndarray, gamma: float, verbose: bool = False) -> WholeSpectrum:
    """The two sums of the likelihood over every mode outside the nullspace, for the template (gamma^2 I + L)^-1 x."""
    L = csr_of(spec)
    m, _, _ = solve_template(L, x, gamma)
    delta = x - m
    null = spec.V[:, :spec.n_null]
    a0 = float((delta ** 2).sum()) - (float(((null.T @ delta) ** 2).sum()) if spec.n_null else 0.0)
    a1 = float((delta * (L @ delta)).sum())
    nodes, weights = spectrum_quadrature(spec, verbose)
    return WholeSpectrum(a0=a0, a1=a1, nodes=nodes, weights=weights, n_modeled=int(x.shape[0] - spec.n_null))


def whole_likelihood(ws: WholeSpectrum, lam: np.ndarray, d: int, rho: float, kappa: float) -> float:
    """Marginal log-likelihood over all modeled modes; ``lam`` holds the computed ones outside the nullspace."""
    a, b = rho * kappa ** 2 + 1.0 - rho, rho
    qc, qn = a + b * lam, a + b * ws.nodes
    if np.any(qc <= 0) or np.any(qn <= 0):
        return -np.inf
    return float(-0.5 * (a * ws.a0 + b * ws.a1) + 0.5 * d * (np.log(qc).sum() + (ws.weights * np.log(qn)).sum())
                 - 0.5 * ws.n_modeled * d * np.log(2 * np.pi))


def fit_whole(ws: WholeSpectrum, lam: np.ndarray, d: int, kappas: Sequence[float]) -> Dict:
    """(rho, kappa) maximizing ``whole_likelihood``: kappa on the grid, rho in [0, 1] for each."""
    from scipy.optimize import minimize_scalar
    best = {"ml": -np.inf, "rho": 0.0, "kappa": 0.0}
    for kappa in kappas:
        kappa = float(kappa)
        inner = minimize_scalar(lambda r: -whole_likelihood(ws, lam, d, r, kappa), bounds=(0.0, 1.0),
                                method="bounded", options={"xatol": 1e-6})
        for rho in (0.0, 1.0, float(inner.x)):
            ml = whole_likelihood(ws, lam, d, rho, kappa)
            if ml > best["ml"]:
                best = {"ml": ml, "rho": rho, "kappa": kappa}
    best["q"] = best["rho"] * (best["kappa"] ** 2 + lam) + 1.0 - best["rho"]
    return best
