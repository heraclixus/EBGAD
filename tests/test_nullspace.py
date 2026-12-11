"""The Laplacian nullspace is counted from the graph, not from the computed eigenvalues."""
import numpy as np
import pytest
import torch

from bridge.graph_ops import compute_laplacian, compute_sparse_laplacian
from ebgad.prep import compute_spectrum, modeled_mask, null_dimension
from soc.soc_bridge import compute_affinity_refined_laplacian, compute_affinity_refined_laplacian_sparse


def random_graph(trial):
    """A small graph with isolated nodes; every third one has self-loops, every second one weights (some zero)."""
    rng = np.random.default_rng(trial)
    n = int(rng.integers(4, 40))
    m = int(rng.integers(0, 2 * n))
    src, dst = rng.integers(0, n, m), rng.integers(0, n, m)
    if trial % 3 == 0:
        loops = rng.integers(0, n, 3)
        src, dst = np.r_[src, loops], np.r_[dst, loops]
    ei = torch.from_numpy(np.vstack([src, dst]).astype(np.int64))
    w = None
    if trial % 2 == 1 and ei.shape[1]:
        w = torch.from_numpy(rng.choice([0.0, 0.5, 1.0, 3.0], ei.shape[1])).float()
    x = torch.from_numpy(rng.normal(size=(n, 5))).float()
    return ei, n, w, x


def self_loops(ei, n, w):
    on = ei[0] == ei[1]
    if w is not None:
        on = on & (w > 0)
    out = np.zeros(n, dtype=bool)
    out[ei[0][on].numpy()] = True
    return out


def zero_eigenvalues(L):
    return int((np.abs(np.linalg.eigvalsh(L.double().numpy())) < 1e-5).sum())


@pytest.mark.parametrize("trial", range(60))
def test_null_dimension_is_the_number_of_zero_eigenvalues(trial):
    ei, n, w, x = random_graph(trial)
    kw = {} if w is None else dict(edge_weight=w, reduce=["max", "add", "mean"][trial % 3])
    loops = self_loops(ei, n, w)
    sparse = compute_sparse_laplacian(ei, n, variant="sym", **kw)
    affinity = compute_affinity_refined_laplacian_sparse(ei, x, n, variant="sym", **kw)
    for L, graph, dense, structure in (
        (compute_laplacian(ei, n, "sym", **kw), "original", True, sparse),
        (sparse.to_dense(), "original", False, sparse),
        (compute_affinity_refined_laplacian(ei, x, n, variant="sym", **kw), "affinity", True, affinity),
        (affinity.to_dense(), "affinity", False, affinity),
    ):
        assert null_dimension(structure, n, graph, dense, loops) == zero_eigenvalues(L), (graph, dense)


def many_components(n_comp=60, seed=0):
    """Disjoint random connected graphs of 2 to 12 nodes each, as an undirected edge list stored once."""
    rng = np.random.default_rng(seed)
    edges, start = [], 0
    for _ in range(n_comp):
        size = int(rng.integers(2, 13))
        nodes = np.arange(start, start + size)
        edges += [(nodes[i], nodes[int(rng.integers(0, i))]) for i in range(1, size)]    # a random tree
        extra = rng.integers(0, size, (size, 2))
        edges += [(nodes[a], nodes[b]) for a, b in extra if a != b]
        start += size
    ei = np.array(edges, dtype=np.int64).T
    x = rng.normal(size=(start, 6)).astype(np.float32)
    return torch.from_numpy(ei), torch.from_numpy(x), start, n_comp


def test_every_component_gives_one_null_mode():
    ei, x, n, n_comp = many_components()
    spec = compute_spectrum(x, ei, n)
    assert spec.n_null == n_comp
    keep = modeled_mask(spec, "drop_nullspace")
    assert int(keep.sum()) == n - n_comp
    assert not keep[:n_comp].any() and keep[n_comp:].all()
    assert np.abs(spec.lam[:n_comp]).max() < 1e-5 < spec.lam[n_comp]
    assert modeled_mask(spec, "legacy").all()


def test_unit_weights_model_the_same_modes():
    """Unit weights added over repeated pairs rescale nothing here: the modeled modes must not change."""
    ei, x, n, n_comp = many_components(seed=3)
    plain = compute_spectrum(x, ei, n)
    for reduce in ("max", "add"):
        weighted = compute_spectrum(x, ei, n, edge_weight=torch.ones(ei.shape[1]), weight_reduce=reduce)
        assert weighted.n_null == plain.n_null == n_comp
        assert int(modeled_mask(weighted, "drop_nullspace").sum()) == int(modeled_mask(plain, "drop_nullspace").sum())


def test_zero_weight_edges_disconnect():
    ei = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]])
    x = torch.from_numpy(np.random.default_rng(0).normal(size=(5, 3))).float()
    assert compute_spectrum(x, ei, 5).n_null == 1
    cut = compute_spectrum(x, ei, 5, edge_weight=torch.tensor([1.0, 1.0, 0.0, 1.0]))
    assert cut.n_null == 2


def test_a_truncated_basis_inside_the_nullspace_is_kept_whole():
    ei, x, n, n_comp = many_components()
    spec = compute_spectrum(x, ei, n, k=20)
    assert spec.n_null == 20 and modeled_mask(spec, "drop_nullspace").all()


def test_the_run_reports_its_modes_and_flags_the_degenerate_case(tmp_path, pipeline):
    ei, x, n, n_comp = many_components()
    y = (np.arange(n) % 17 == 0).astype(np.int64)
    path = tmp_path / "parts.npz"
    np.savez(path, x=x.numpy(), edge_index=ei.numpy(), y=y)
    res, _, text = pipeline(str(path), sub="full")
    assert (res["modes_computed"], res["null_modes"], res["k"]) == (n, n_comp, n - n_comp)
    assert not res["degenerate"] and "warning" not in text
    res, _, text = pipeline(str(path), ["--k", "20"], sub="truncated")
    assert (res["modes_computed"], res["null_modes"], res["k"]) == (20, 20, 20)
    assert res["degenerate"] and "computed modes are in the Laplacian nullspace" in text
