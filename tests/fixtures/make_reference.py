"""Rewrite tests/fixtures/reference with the outputs of the current pipeline.

    python tests/fixtures/make_reference.py

Run it only when a change to the method is intended, and say in the commit what moved. The cases and their
options are those of tests/test_reference.py; the two default cases also store the relabeling gate and the null
check (--permute-check --null-check 30). The references in the repository were written on macOS (arm64).
"""
import contextlib
import io
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))

import run_ebgad  # noqa: E402
from test_reference import CASES  # noqa: E402

GATES = ["--permute-check", "--null-check", "30"]

for name, (graph, extra) in sorted(CASES.items()):
    gates = GATES if not extra else []
    with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
        run_ebgad.main(["--dataset", os.path.join(HERE, graph + ".npz"), "--cache-dir", "", "--out", tmp] + extra + gates)
        shutil.copy(os.path.join(tmp, graph + ".json"), os.path.join(HERE, "reference", name + ".json"))
        shutil.copy(os.path.join(tmp, graph + "_scores.npz"), os.path.join(HERE, "reference", name + "_scores.npz"))
    print("wrote", name)
