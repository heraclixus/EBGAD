"""Which spectrum is computed: the full-spectrum request applies to both graph operators, at any size."""
import os

import numpy as np
import torch

import ebgad.prep as prep
from conftest import FIXTURES


def fixture_graph(name="iso600_s5"):
    z = np.load(os.path.join(FIXTURES, name + ".npz"))
    x = prep.preprocess_features(torch.from_numpy(z["x"]), torch.from_numpy(z["edge_index"]))
    return x, torch.from_numpy(z["edge_index"]), x.shape[0]


def test_full_spectrum_request_reaches_the_affinity_operator(monkeypatch):
    x, ei, n = fixture_graph()
    dense = prep.compute_spectrum(x, ei, n, graph="affinity")              # small graph: dense by default
    assert dense.k == n and not dense.truncated

    # Past the size where the affinity operator falls back to its lowest modes, force_full must still give
    # every mode: per component when the components are small ...
    monkeypatch.setattr(prep, "AFFINITY_DENSE_N", 100)
    blocks = prep.compute_spectrum(x, ei, n, graph="affinity", force_full=True)
    assert blocks.k == n and not blocks.truncated and blocks.n_null == dense.n_null
    np.testing.assert_allclose(blocks.lam, dense.lam, atol=1e-8)
    # ... and from the dense matrix otherwise, which is the default computation again.
    monkeypatch.setattr(prep, "BLOCK_MAX_SIZE", 10)
    forced = prep.compute_spectrum(x, ei, n, graph="affinity", force_full=True)
    np.testing.assert_array_equal(forced.lam, dense.lam)
    np.testing.assert_array_equal(forced.V, dense.V)


def test_full_affinity_spectrum_has_its_own_cache_entry(monkeypatch, tmp_path):
    """The full spectrum must not be read from, or written over, the cached lowest modes of the same graph."""
    x, ei, n = fixture_graph()
    monkeypatch.setattr(prep, "AFFINITY_DENSE_N", 100)
    first = prep.compute_spectrum(x, ei, n, graph="affinity", force_full=True, cache_dir=str(tmp_path), cache_tag="g")
    files = sorted(f.name for f in tmp_path.iterdir())
    assert len(files) == 1 and "_kNonefull_" in files[0]
    again = prep.compute_spectrum(x, ei, n, graph="affinity", force_full=True, cache_dir=str(tmp_path), cache_tag="g")
    np.testing.assert_array_equal(again.lam, first.lam)
    assert again.n_null == first.n_null and again.k == n
    # below the threshold there is one spectrum, under the name it always had
    monkeypatch.setattr(prep, "AFFINITY_DENSE_N", 8000)
    prep.compute_spectrum(x, ei, n, graph="affinity", cache_dir=str(tmp_path), cache_tag="g")
    assert any("_kNone_" in f.name for f in tmp_path.iterdir())


def test_block_and_dense_routes_span_the_same_eigenspaces():
    """The per-component spectrum of the input graph agrees with the dense one, eigenvalue by eigenvalue.

    On a graph without isolated nodes: the two builders differ on those (see ``null_dimension``).
    """
    x, ei, n = fixture_graph("sbm1500_s0")
    dense = prep.compute_spectrum(x, ei, n)
    blocks = prep.compute_spectrum(x, ei, n, force_full=True)
    assert blocks.n_null == dense.n_null
    np.testing.assert_allclose(blocks.lam, dense.lam, atol=1e-6)
    # same projector onto the modeled modes (eigenvectors are only defined up to rotations inside eigenspaces)
    keep_d, keep_b = prep.modeled_mask(dense, "drop_nullspace"), prep.modeled_mask(blocks, "drop_nullspace")
    probe = np.random.default_rng(0).normal(size=(n, 4))
    Pd = dense.V[:, keep_d] @ (dense.V[:, keep_d].T @ probe)
    Pb = blocks.V[:, keep_b] @ (blocks.V[:, keep_b].T @ probe)
    np.testing.assert_allclose(Pb, Pd, atol=1e-5)


def test_dense_eigh_beyond_the_lapack_limit(monkeypatch):
    """Above the 32-bit workspace limit another routine is used; it must give the same eigenpairs."""
    rng = np.random.default_rng(0)
    A = rng.standard_normal((40, 40))
    A = torch.from_numpy(A + A.T)
    w0, v0 = prep.dense_eigh(A)
    assert isinstance(prep.numpy_lapack_is_64bit(), bool)
    monkeypatch.setattr(prep, "LAPACK_32BIT_MAX_N", 10)
    for is_64 in (True, False):                                          # numpy's routine, then scipy's
        monkeypatch.setattr(prep, "numpy_lapack_is_64bit", lambda value=is_64: value)
        w, v = prep.dense_eigh(A.clone())
        np.testing.assert_allclose(w.numpy(), w0.numpy(), atol=1e-10)
        np.testing.assert_allclose(np.abs(v.numpy().T @ v0.numpy()), np.eye(40), atol=1e-8)
