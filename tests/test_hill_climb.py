"""Check the Python hill climber on the round-2 fixtures (MATLAB's outputs).

An exact match with MATLAB is not possible: many moves are exact score ties
(BDeu gives equivalent graphs the same score), and MATLAB's choice between
them depends on its own floating-point rounding. Checked separately: on every
client, the Python and MATLAB move sequences are identical up to the first
such tie.

So this test checks what must always hold, and reports the comparison:
  * the result is acyclic and uses only skeleton edges
  * it scores at least as well as the empty graph (the search starts there)
  * printed: whether the graph equals MATLAB's A_k, and which edges differ

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest tests/test_hill_climb.py -v -s
"""
import glob
import os

import networkx as nx
import numpy as np
import pytest

from fedcsl.csl.bdeu import bdeu_local_score
from fedcsl.csl.hill_climb import hill_climb

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")
FILES = sorted(glob.glob(os.path.join(REF_DIR, "*", "round2_client*.npz"))) if REF_DIR else []


def total_score(A, data, n_levels):
    return sum(bdeu_local_score(data, i, np.flatnonzero(A[:, i]).tolist(), n_levels) for i in range(A.shape[0]))


@pytest.mark.skipif(not FILES, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
@pytest.mark.parametrize("path", FILES, ids=lambda p: os.path.relpath(p, REF_DIR))
def test_hill_climb_on_fixtures(path):
    ref = np.load(path)
    n = int(np.sqrt(ref["A_k"].size))
    data = ref["dataset"].astype(int) - 1          # MATLAB data starts at 1
    n_levels = data.max(axis=0) + 1
    skeleton = ref["skeleton"].reshape(n, n) > 0.5
    A_matlab = ref["A_k"].reshape(n, n) > 0.5

    A_python = hill_climb(data, skeleton) > 0.5

    only_matlab = [(int(x), int(y)) for x, y in zip(*np.nonzero(A_matlab & ~A_python))]
    only_python = [(int(x), int(y)) for x, y in zip(*np.nonzero(A_python & ~A_matlab))]
    same = not only_matlab and not only_python
    print(f"\n{os.path.relpath(path, REF_DIR)}: {'same as MATLAB' if same else 'differs from MATLAB'}"
          + ("" if same else f" (only MATLAB {only_matlab}, only Python {only_python})"))

    assert nx.is_directed_acyclic_graph(nx.DiGraph(A_python.astype(int)))
    assert not (A_python & ~skeleton).any(), "edge outside the skeleton"
    empty = np.zeros_like(A_python)
    assert total_score(A_python, data, n_levels) >= total_score(empty, data, n_levels)
