"""Preprocessing: features, spectrum, template, residual.

Mirrors the preprocessing of the paper's experiment code (``SOCTrainer._setup``, at the tag neurips2026) so
that the paper's equilibrium numbers reproduce, but keeps everything in plain
numpy float64 after the eigendecomposition and caches eigenpairs on disk.

Order of operations (as in the code that produced the paper's tables):
    raw x -> [PCA on raw x] -> z-score -> spectrum -> template -> residual
The appendix states PCA after z-scoring; ``pca_order="paper"`` gives that.

Nullspace. The eigenvalue 0 of the Laplacian has one eigenvector per connected component. Its multiplicity is
counted from the graph (``null_dimension``), not from the computed eigenvalues: those come out as rounding noise
of either sign around 1e-7, and a tolerance on them drops an arbitrary subset (on Amazon, with 331 components,
216 or 69 of the null modes depending on the rounding).

Edge weights. With ``edge_weight`` the Laplacian is that of the weighted graph, L = I - D^-1/2 W D^-1/2 with
weighted degrees, and everything downstream (template, fit, scores, nulls) is unchanged: they only see the
eigenpairs. ``resolve_edge_weights`` turns the ``--edge-weights`` choice of the entry points into the weights.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import torch

from bridge.encoder import PCAEncoder
from bridge.graph_ops import (
    GraphEigenTruncated,
    compute_laplacian,
    compute_sparse_laplacian,
    symmetric_edge_weights,
)
from soc.soc_bridge import (
    affinity_to_weights,
    compute_affinity_refined_laplacian,
    compute_affinity_refined_laplacian_sparse,
    compute_local_affinity,
    compute_template,
)

LARGE_N = 20_000          # >= this: truncated LOBPCG spectrum (as in _setup)
AFFINITY_DENSE_N = 8_000  # affinity-refined Laplacian: dense eigh below this
BLOCK_MAX_SIZE = 5_000    # block-diagonal exact spectrum when every component is at most this large
FULL_BLOCK_MAX_N = 30_000 # ... and the dense n x n basis fits in memory (n^2 * 8 bytes)


EDGE_WEIGHT_MODES = ("auto", "none", "count")


def resolve_edge_weights(data, mode: str = "auto", reduce: str = "max"):
    """Edge weights of a run: ``(edge_weight or None, reduce, label)``.

    auto   the weights stored with the graph (``data.edge_weight``), if any; otherwise unweighted
    none   unweighted: every linked pair weighs 1, whatever the graph stores
    count  the weight of a pair is the number of its stored entries, so a reciprocated or repeated edge weighs
           more. A self-loop is its own reverse and counts twice, so the weights are W = A + A^T for a stored
           matrix A. If every pair then has the same count (any graph stored as a symmetric matrix), the
           weights carry nothing and the unweighted graph is used.

    ``label`` says what was used: "none", "data", "count", or "count-uniform" for the last case.
    """
    if mode not in EDGE_WEIGHT_MODES:
        raise ValueError(f"edge-weight mode must be one of {EDGE_WEIGHT_MODES}, got {mode!r}")
    if mode == "count":
        ei = data.edge_index
        w = torch.ones(ei.shape[1], dtype=torch.float64)
        w[ei[0] == ei[1]] = 2.0
        _, pair_weights = symmetric_edge_weights(ei, int(data.x.shape[0]), w, "add")
        if pair_weights.numel() == 0 or bool((pair_weights == pair_weights[0]).all()):
            return None, reduce, "count-uniform"
        return w, "add", "count"
    stored = getattr(data, "edge_weight", None)
    if mode == "none" or stored is None:
        return None, reduce, "none"
    return stored, reduce, "data"


def weight_tag(edge_weight, reduce: str) -> str:
    """Short digest of the weights, so that cached spectra of different weightings never mix."""
    if edge_weight is None:
        return ""
    w = np.ascontiguousarray(torch.as_tensor(edge_weight).detach().cpu().numpy().astype(np.float64))
    return "_w" + hashlib.md5(w.tobytes() + reduce.encode()).hexdigest()[:8]


def largest_component(L_sparse: torch.Tensor, n: int) -> int:
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    L = L_sparse.coalesce()
    idx = L.indices().numpy()
    A = sp.csr_matrix((np.ones(idx.shape[1]), (idx[0], idx[1])), shape=(n, n))
    _, labels = connected_components(A, directed=False)
    return int(np.bincount(labels).max())


LAPACK_32BIT_MAX_N = 32_766   # syevd needs a workspace of 1 + 6n + 2n^2 numbers; above this it overflows 32 bits


def numpy_lapack_is_64bit() -> bool:
    """Whether numpy is linked against a LAPACK with 64-bit integers (the wheels from PyPI are)."""
    try:
        text = str(np.show_config(mode="dicts")["Build Dependencies"]["lapack"]).lower()
    except Exception:
        return False
    return "use64bitint" in text or "ilp64" in text


def dense_eigh(L_dense: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Eigenpairs of a dense symmetric matrix, also above 32,766 rows.

    torch.linalg.eigh calls LAPACK's syevd through a 32-bit interface, and its workspace no longer fits once
    n exceeds 32,766: the call then fails without a usable message. numpy runs the same routine with 64-bit
    integers when its LAPACK was built that way; otherwise scipy's driver "evr" is used, which needs only O(n)
    workspace but can take many hours on a graph with large groups of equal eigenvalues.
    """
    n = int(L_dense.shape[-1])
    if n <= LAPACK_32BIT_MAX_N:
        return torch.linalg.eigh(L_dense)
    if numpy_lapack_is_64bit():
        w, v = np.linalg.eigh(L_dense.numpy())
    else:
        import scipy.linalg
        print(f"  note: numpy's LAPACK has 32-bit integers; using scipy's 'evr' driver for the {n} x {n} "
              f"eigendecomposition (slow when many eigenvalues coincide)", flush=True)
        w, v = scipy.linalg.eigh(L_dense.numpy(), driver="evr", overwrite_a=True, check_finite=False)
    return torch.from_numpy(w), torch.from_numpy(v)


def auto_truncation(n: int) -> Optional[int]:
    """Paper's auto-k rule (SOCTrainer._setup)."""
    if n >= 1_000_000:
        return 128
    if n >= 500_000:
        return 200
    if n >= 100_000:
        return 300
    if n >= LARGE_N:
        return 500
    return None


def preprocess_features(
    x_raw: torch.Tensor,
    edge_index: torch.Tensor,
    pca: Optional[int] = None,
    pca_order: str = "code",
) -> torch.Tensor:
    """z-scored (optionally PCA-projected) features, float32 torch."""
    x = x_raw.float()
    use_pca = pca is not None and x.shape[1] > int(pca)
    if use_pca and pca_order == "code":
        enc = PCAEncoder(x.shape[1], int(pca))
        enc.fit(x)
        x = enc.encode(x, edge_index)
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, keepdim=True).clamp(min=1e-8)  # unbiased, as torch default
    x = (x - mean) / std
    if use_pca and pca_order == "paper":
        enc = PCAEncoder(x.shape[1], int(pca))
        enc.fit(x)
        x = enc.encode(x, edge_index)
    return x


@dataclass
class Spectrum:
    lam: np.ndarray            # (k,) eigenvalues of the selected Laplacian
    V: np.ndarray              # (n, k) eigenvectors (float64)
    L_sparse: torch.Tensor     # sparse (n, n) Laplacian of the selected operator
    graph: str
    k: int
    truncated: bool
    n_null: int = 0            # how many of the computed modes (the first ones) span the Laplacian nullspace
    cache_path: Optional[str] = None   # file of the cached eigenpairs, if any (the quadrature of wholefit.py sits beside it)
    edgeless: Optional[np.ndarray] = None   # nodes whose diagonal is 1 in the decomposed matrix and 0 in L_sparse


def null_dimension(L_sparse: torch.Tensor, n: int, graph: str, dense: bool, self_loop: np.ndarray) -> int:
    """Exact multiplicity of the eigenvalue 0 of the Laplacian that was decomposed, from the graph's structure.

    Every connected component with at least two nodes contributes one null mode. A node without neighbors is a
    1 x 1 block whose eigenvalue is its diagonal entry: 0 when its only edge is a self-loop; for a node with no
    edge at all, 1 in the dense builders and in the affinity operator and 0 in the sparse builder of the input
    graph (``dense`` says which matrix was decomposed). Edges of weight zero do not connect.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    L = L_sparse.coalesce()
    idx = L.indices().numpy()
    vals = L.values().numpy()
    off = (idx[0] != idx[1]) & (vals != 0)
    A = sp.csr_matrix((np.ones(int(off.sum())), (idx[0][off], idx[1][off])), shape=(n, n))
    ncomp, labels = connected_components(A, directed=False)
    sizes = np.bincount(labels, minlength=ncomp)
    single = sizes[labels] == 1
    if graph == "affinity":
        diag = np.zeros(n)
        on = idx[0] == idx[1]
        diag[idx[0][on]] = vals[on]
        null_single = single & (np.abs(diag) < 1e-6)
    else:
        null_single = single & (self_loop | (not dense))
    return int((sizes > 1).sum() + null_single.sum())


def edgeless_nodes(L_sparse: torch.Tensor, n: int, self_loop: np.ndarray) -> np.ndarray:
    """Nodes without any edge. The dense Laplacian of the input graph has 1 on their diagonal, the sparse one 0."""
    L = L_sparse.coalesce()
    idx = L.indices().numpy()
    vals = L.values().numpy()
    off = (idx[0] != idx[1]) & (vals != 0)
    linked = np.zeros(n, dtype=bool)
    linked[idx[0][off]] = True
    return np.where(~linked & ~self_loop)[0]


def modeled_mask(spec: "Spectrum", mode: str) -> np.ndarray:
    """Which computed modes are modeled: all of them ("legacy") or all but the nullspace ("drop_nullspace").

    The environment variable EBGAD_SUBSPACE ("keep" or "drop") overrides the mode. If every computed mode is
    in the nullspace (a truncated spectrum of a graph with many components), all are kept.
    """
    forced = os.environ.get("EBGAD_SUBSPACE")
    if forced == "keep":
        mode = "legacy"
    elif forced == "drop":
        mode = "drop_nullspace"
    k = len(spec.lam)
    if mode in ("legacy", "full", "all"):
        return np.ones(k, dtype=bool)
    if mode in ("drop_nullspace", "exclude_nullspace", "project_nullspace"):
        mask = np.arange(k) >= min(int(spec.n_null), k)
        return mask if mask.any() else np.ones(k, dtype=bool)
    raise ValueError(f"Unknown modeled_subspace mode: {mode!r}")


def _sparse_diag(L: torch.Tensor) -> torch.Tensor:
    L = L.coalesce()
    idx = L.indices()
    vals = L.values()
    mask = idx[0] == idx[1]
    diag = torch.zeros(L.shape[0], dtype=vals.dtype)
    diag[idx[0][mask]] = vals[mask]
    return diag


def block_diagonal_eigh(L_sparse: torch.Tensor, n: int, max_block: int = 5000) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """Full spectrum of a Laplacian with many small connected components.

    The Laplacian is block-diagonal over components, so its eigenpairs are
    the union of the components' eigenpairs. Returns (lam, V) with V dense
    n x n (memory n^2 * 8 bytes; caller checks n), or None if some component
    exceeds ``max_block`` nodes. YelpChi's R-U-R graph (23,831 nodes,
    7,308 components, largest 47) is the motivating case: its 500 smallest
    eigenvalues are all nullspace, so any truncated spectrum is degenerate.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components
    L = L_sparse.coalesce()
    idx = L.indices().numpy()
    vals = L.values().numpy().astype(np.float64)
    Ls = sp.csr_matrix((vals, (idx[0], idx[1])), shape=(n, n))
    ncomp, labels = connected_components(Ls, directed=False)
    sizes = np.bincount(labels)
    if sizes.max() > max_block:
        return None
    lam = np.empty(n)
    V = np.zeros((n, n))
    col = 0
    for c in range(ncomp):
        nodes = np.where(labels == c)[0]
        block = Ls[nodes][:, nodes].toarray()
        w, U = np.linalg.eigh(0.5 * (block + block.T))
        lam[col:col + len(nodes)] = w
        V[np.ix_(nodes, np.arange(col, col + len(nodes)))] = U
        col += len(nodes)
    return lam, V


def compute_spectrum(
    x: torch.Tensor,
    edge_index: torch.Tensor,
    n: int,
    graph: str = "original",
    k: Optional[int] = None,
    seed: int = 0,
    cache_dir: Optional[str] = None,
    cache_tag: str = "",
    force_full: bool = False,
    edge_weight: Optional[torch.Tensor] = None,
    weight_reduce: str = "max",
) -> Spectrum:
    """Eigenpairs of the selected operator's symmetric-normalized Laplacian.

    ``graph="original"`` uses the input edge set; ``graph="affinity"`` uses
    the affinity-refined reweighting of the same edge set (Appendix B).
    Full dense eigh below LARGE_N nodes (below AFFINITY_DENSE_N for the affinity operator, whose 500 lowest
    modes are used from there on), seeded LOBPCG above, unless
    ``force_full`` (then dense, via the block-diagonal route when the graph
    is a union of small components; n^2 * 8 bytes of memory).
    With ``edge_weight`` both operators are those of the weighted graph.
    """
    ew = dict(edge_weight=edge_weight, reduce=weight_reduce)
    cache_tag = cache_tag + weight_tag(edge_weight, weight_reduce)
    if graph == "original":
        L_sparse = compute_sparse_laplacian(edge_index, n, variant="sym", **ew)
    elif graph == "affinity":
        L_sparse = compute_affinity_refined_laplacian_sparse(edge_index, x, n, variant="sym", **ew)
    else:
        raise ValueError(f"unknown graph operator {graph!r}")

    # Structural rule (no per-dataset choice): a graph that is a union of small
    # components gets its exact full spectrum per component whenever the dense
    # n x n eigenbasis fits in memory; a truncated basis on such a graph is
    # pure nullspace (YelpChi R-U-R: 7,308 components, largest 47).
    if k is None and not force_full and n >= LARGE_N and n <= FULL_BLOCK_MAX_N:
        if largest_component(L_sparse, n) <= BLOCK_MAX_SIZE:
            force_full = True
    k_eff = None if force_full else (k if k is not None else auto_truncation(n))
    truncated = k_eff is not None
    # Which matrix is decomposed below: a dense Laplacian, or the sparse one (LOBPCG, block-diagonal route).
    if graph == "original":
        if truncated:
            dense = n <= 2 * k_eff
        elif force_full or n >= LARGE_N:
            dense = largest_component(L_sparse, n) > BLOCK_MAX_SIZE
        else:
            dense = True
    else:
        # Full spectrum below AFFINITY_DENSE_N nodes, or when asked for (force_full): per component when the
        # components are small, dense otherwise. In between, the 500 lowest modes, as in the paper's code.
        full_affinity = not truncated and (n < AFFINITY_DENSE_N or force_full)
        affinity_blocks = (full_affinity and n >= AFFINITY_DENSE_N
                           and largest_component(L_sparse, n) <= BLOCK_MAX_SIZE)
        dense = full_affinity and not affinity_blocks
    loops = edge_index[0] == edge_index[1]
    if edge_weight is not None:
        loops = loops & (torch.as_tensor(edge_weight).reshape(-1) > 0)
    self_loop = np.zeros(n, dtype=bool)
    self_loop[edge_index[0][loops].cpu().numpy()] = True
    n_null = null_dimension(L_sparse, n, graph, dense, self_loop)
    edgeless = edgeless_nodes(L_sparse, n, self_loop) if (graph == "original" and dense) else None
    key = None
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        # The affinity operator has two spectra with k_eff = None from AFFINITY_DENSE_N nodes on: its 500 lowest
        # modes, and the full one when asked for.
        k_tag = f"{k_eff}full" if (graph == "affinity" and full_affinity and n >= AFFINITY_DENSE_N) else f"{k_eff}"
        h = hashlib.md5(f"{cache_tag}|{graph}|{k_tag}|{seed}|{n}".encode()).hexdigest()[:10]
        key = os.path.join(cache_dir, f"spec_{cache_tag}_{graph}_k{k_tag}_s{seed}_{h}.npz")

    if key and os.path.exists(key):
        z = np.load(key)
        return Spectrum(z["lam"], z["V"], L_sparse, graph, int(z["V"].shape[1]), truncated,
                        min(n_null, int(z["V"].shape[1])), cache_path=key, edgeless=edgeless)

    # Dense paths run eigh in float64 (the paper's SOCTrainer path used float32,
    # which leaves ~1e-3 eigenvector error; exact nulls and the permutation
    # gate want better). Truncated paths keep the seeded LOBPCG in float32.
    if graph == "original":
        if not truncated:
            bd = block_diagonal_eigh(L_sparse, n) if (force_full or n >= LARGE_N) else None
            if bd is not None:
                lam, V = (torch.from_numpy(bd[0]), torch.from_numpy(bd[1]))
            else:
                L_dense = compute_laplacian(edge_index, n, variant="sym", **ew).double()
                lam, V = dense_eigh(L_dense)
                del L_dense
        else:
            ge = GraphEigenTruncated(edge_index, n, k=k_eff, variant="sym", seed=seed, **ew)
            lam, V = ge.lam_L, ge.V
    else:
        bd = block_diagonal_eigh(L_sparse, n) if affinity_blocks else None
        if bd is not None:
            lam, V = (torch.from_numpy(bd[0]), torch.from_numpy(bd[1]))
        elif dense or affinity_blocks:
            L_dense = compute_affinity_refined_laplacian(edge_index, x, n, variant="sym", **ew).double()
            lam, V = dense_eigh(L_dense)
            del L_dense
        else:
            ge = GraphEigenTruncated.from_sparse_laplacian(
                L_sparse, k=k_eff or auto_truncation(max(n, LARGE_N)) or 500, seed=seed,
            )
            lam, V = ge.lam_L, ge.V

    lam_np = lam.detach().cpu().numpy().astype(np.float64)
    V_np = V.detach().cpu().numpy().astype(np.float64)
    if truncated:
        lam_np, V_np = rayleigh_ritz_refine(L_sparse, V_np)
    order = np.argsort(lam_np)
    lam_np, V_np = lam_np[order], V_np[:, order]
    if key:
        np.savez(key, lam=lam_np, V=V_np)
    return Spectrum(lam_np, V_np, L_sparse, graph, int(V_np.shape[1]), truncated, min(n_null, int(V_np.shape[1])),
                    cache_path=key, edgeless=edgeless)


def rayleigh_ritz_refine(L_sparse: torch.Tensor, V: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Orthonormalize a LOBPCG basis in float64 and re-diagonalize L on it.

    torch.lobpcg returns a float32 basis whose orthonormality error (~1e-4)
    is enough to bias the exact chi-squared nulls when d is large (Questions,
    d = 301: KS 0.04 against the simulated null). Ritz vectors on the
    orthonormalized span fix this at O(n k^2 + k^3) cost.
    """
    W, _ = np.linalg.qr(V)
    L = L_sparse.coalesce().double()
    LW = torch.sparse.mm(L, torch.from_numpy(W)).numpy()
    H = W.T @ LW
    H = 0.5 * (H + H.T)
    lam, U = np.linalg.eigh(H)
    return lam, W @ U


@dataclass
class Prepared:
    name: str
    gamma: float
    template: str
    graph: str
    subspace: str
    n: int
    d: int
    k: int                    # modeled modes
    truncated: bool           # spectrum is a LOBPCG truncation (k << n)
    x: np.ndarray             # (n, d) processed features
    m: np.ndarray             # (n, d) template
    delta: np.ndarray         # (n, d) residual x - m
    lam: np.ndarray           # (k,) modeled eigenvalues
    V: np.ndarray             # (n, k) modeled eigenvectors
    Xi: np.ndarray            # (k, d) = V^T delta
    M_hat: np.ndarray         # (k, d) = V^T m
    S: np.ndarray             # (k,) spectral energies of delta
    lev: np.ndarray           # (n,) leverage h_i = sum_j V_ij^2
    delta_perp_sq: np.ndarray # (n,) ||delta_i||^2 - ||(V V^T delta)_i||^2
    L_sparse: torch.Tensor
    L_diag: np.ndarray        # (n,) diagonal of the sparse Laplacian
    edge_index: torch.Tensor
    k_computed: int = 0       # eigenpairs computed, before the nullspace is left out
    n_null: int = 0           # how many of them span the Laplacian nullspace
    whole: Optional[object] = None   # wholefit.WholeSpectrum of a truncated run: the likelihood sums over every mode

    @property
    def degenerate(self) -> bool:
        """Every computed mode is nullspace: a truncated spectrum of a graph with at least that many components.

        The modes are then kept (there is nothing else), but they only say which component a node is in.
        """
        return self.k_computed > 0 and self.n_null >= self.k_computed


def prepare(
    name: str,
    data,
    gamma: float,
    template: str = "low",
    graph: str = "original",
    pca: Optional[int] = None,
    k: Optional[int] = None,
    subspace: str = "drop_nullspace",
    seed: int = 0,
    cache_dir: Optional[str] = None,
    pca_order: str = "code",
    _spectrum_cache: Optional[Dict[Tuple, Spectrum]] = None,
    force_full: bool = False,
    edge_weight: Optional[torch.Tensor] = None,
    weight_reduce: str = "max",
    fit: str = "whole",
) -> Prepared:
    """Build the residual field for one template bandwidth gamma.

    ``edge_weight`` (one nonnegative weight per column of ``data.edge_index``) makes the graph weighted; see
    ``resolve_edge_weights`` for the choices of the entry points.

    ``fit`` matters for a truncated spectrum only. "whole" also prepares the likelihood sums over every mode
    (``wholefit.py``), so that the fit is the one the full spectrum would give; "modes" leaves the fit to the
    computed modes, as in the paper's code. The residual field and the modes that the scores use are the same
    either way. The whole-spectrum sums are prepared for the template "low" with the nullspace left out.
    """
    if fit not in ("whole", "modes"):
        raise ValueError(f"fit must be 'whole' or 'modes', got {fit!r}")
    x = preprocess_features(data.x, data.edge_index, pca=pca, pca_order=pca_order)
    n, d = x.shape
    edge_index = data.edge_index

    skey = (name, graph, k, seed, pca, pca_order, force_full, weight_tag(edge_weight, weight_reduce))
    spec = None
    if _spectrum_cache is not None:
        spec = _spectrum_cache.get(skey)
    if spec is None:
        spec = compute_spectrum(
            x, edge_index, n, graph=graph, k=k, seed=seed,
            cache_dir=cache_dir, cache_tag=f"{name}_pca{pca}_{pca_order}_f64",
            force_full=force_full, edge_weight=edge_weight, weight_reduce=weight_reduce,
        )
        if _spectrum_cache is not None:
            _spectrum_cache[skey] = spec

    lam_all_t = torch.from_numpy(spec.lam).double()
    V_all_t = torch.from_numpy(spec.V).double()
    x64 = x.double()

    node_weights = None
    if template.startswith("affinity"):
        aff = compute_local_affinity(x, edge_index, n, edge_weight, weight_reduce)
        node_weights = affinity_to_weights(aff).double()
    x_np = x64.numpy()
    if template.endswith("_unit"):
        nw = node_weights.numpy() if node_weights is not None else None
        m_np = unit_gain_template(x_np, spec.V, spec.lam, float(gamma), nw)
    else:
        m_t = compute_template(
            x64, V_all_t, lam_all_t, template_type=template, gamma=float(gamma), nu=1.0,
            node_weights=node_weights,
        )
        m_np = m_t.numpy().astype(np.float64)

    keep = torch.from_numpy(modeled_mask(spec, subspace))
    lam_mod = lam_all_t[keep].numpy().astype(np.float64)
    V_mod = V_all_t[:, keep].numpy().astype(np.float64)
    delta = x_np - m_np
    Xi = V_mod.T @ delta
    M_hat = V_mod.T @ m_np
    S = (Xi ** 2).sum(axis=1)
    V2 = V_mod ** 2
    lev = V2.sum(axis=1)
    proj_sq = ((V_mod @ Xi) ** 2).sum(axis=1)
    delta_perp_sq = np.maximum((delta ** 2).sum(axis=1) - proj_sq, 0.0)
    L_diag = _sparse_diag(spec.L_sparse).numpy().astype(np.float64)

    whole = None
    k_all, n_null = len(spec.lam), int(spec.n_null)
    nullspace_left_out = n_null < k_all and bool(np.array_equal(keep.numpy(), np.arange(k_all) >= n_null))
    if fit == "whole" and spec.truncated and template == "low" and nullspace_left_out:
        from .wholefit import whole_spectrum_terms
        whole = whole_spectrum_terms(spec, x_np, float(gamma), verbose=True)

    return Prepared(
        name=name, gamma=float(gamma), template=template, graph=graph, subspace=subspace,
        n=int(n), d=int(d), k=int(V_mod.shape[1]), truncated=bool(spec.truncated),
        x=x_np, m=m_np, delta=delta, lam=lam_mod, V=V_mod, Xi=Xi, M_hat=M_hat, S=S,
        lev=lev, delta_perp_sq=delta_perp_sq,
        L_sparse=spec.L_sparse, L_diag=L_diag, edge_index=edge_index,
        k_computed=int(spec.V.shape[1]), n_null=int(spec.n_null), whole=whole,
    )


def unit_gain_template(x: np.ndarray, V: np.ndarray, lam: np.ndarray, gamma: float,
                       node_weights: Optional[np.ndarray] = None) -> np.ndarray:
    """Unit-DC-gain Matern template m = V diag(gamma^2 / (gamma^2 + lam)) V^T (W x).

    Gains lie in (0, 1], so the residual operator T = I - S has eigenvalues
    lam / (gamma^2 + lam) in [0, 1): singular only on the Laplacian
    nullspace, which is exactly the unmodeled subspace. This makes the
    change-of-variables likelihood of x (with the Jacobian) well defined
    for every gamma, so gamma can be EB-fitted like rho and kappa
. The paper's unnormalized template has gains
    1 / (gamma^2 + lam) that exceed one and a singular T at
    lam = 1 - gamma^2 for gamma < 1.
    """
    xw = x * node_weights[:, None] if node_weights is not None else x
    g = gamma ** 2 / (gamma ** 2 + np.maximum(lam, 0.0))
    return V @ (g[:, None] * (V.T @ xw))


def permute_data(data, perm: np.ndarray):
    """Relabel nodes by ``perm`` (new index i holds old node perm[i])."""
    from copy import copy
    inv = np.empty_like(perm)
    inv[perm] = np.arange(len(perm))
    inv_t = torch.from_numpy(inv).long()
    out = copy(data)
    out.x = data.x[torch.from_numpy(perm).long()]
    out.y = data.y[torch.from_numpy(perm).long()]
    out.edge_index = inv_t[data.edge_index]
    return out
