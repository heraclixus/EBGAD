"""Shared helpers: run the pipeline of run_ebgad.py on a fixture graph and read what it wrote."""
import contextlib
import io
import json
import os
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXTURES = os.path.join(ROOT, "tests", "fixtures")
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def fixture_path(graph: str) -> str:
    return os.path.join(FIXTURES, graph + ".npz")


def run_pipeline(graph_file: str, out_dir: str, extra=()):
    """Run run_ebgad.main on a graph file; returns (result dict, {score name: array}, printed text)."""
    import run_ebgad
    from data_utils import dataset_name

    argv = ["--dataset", graph_file, "--cache-dir", "", "--out", str(out_dir)] + list(extra)
    text = io.StringIO()
    with contextlib.redirect_stdout(text):
        run_ebgad.main(argv)
    name = dataset_name(graph_file)
    with open(os.path.join(out_dir, name + ".json")) as fh:
        res = json.load(fh)
    z = np.load(os.path.join(out_dir, name + "_scores.npz"))
    return res, {k: z[k] for k in z.files}, text.getvalue()


@pytest.fixture
def pipeline(tmp_path):
    def _run(graph: str, extra=(), sub="run"):
        path = graph if graph.endswith(".npz") else fixture_path(graph)
        return run_pipeline(path, tmp_path / sub, extra)
    return _run
