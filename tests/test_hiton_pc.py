"""Check the Python HITON-PC against the MATLAB reference outputs (fixtures).

For every variable of every client, the neighbours found by hiton_pc must be
exactly the 1s in that variable's row of `cn_mask` (MATLAB's HITONPC_G2_plus).

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest tests/test_hiton_pc.py -v -s

`-s` shows, per client file, MATLAB's and Python's neighbours side by side
for every variable, plus a summary. Skipped when FEDCSL_REFERENCE_DIR is not set.
"""
import glob
import os

import numpy as np
import pytest

from fedcsl.csl.hiton_pc import hiton_pc

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")
FILES = sorted(glob.glob(os.path.join(REF_DIR, "*", "round1_client*.npz"))) if REF_DIR else []


@pytest.mark.skipif(not FILES, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
@pytest.mark.parametrize("path", FILES, ids=lambda p: os.path.relpath(p, REF_DIR))
def test_hiton_pc_neighbours_match_matlab(path):
    ref = np.load(path)
    data = ref["dataset"].astype(int) - 1          # MATLAB data starts at 1
    n_levels = data.max(axis=0) + 1                # = MATLAB's ns = max(data), per client
    alpha, max_k = float(ref["alpha"]), int(ref["max_k"])
    cn_mask = ref["cn_mask"]                       # row i = MATLAB's neighbours of variable i
    n_vars = data.shape[1]

    print(f"\n\n{os.path.relpath(path, REF_DIR)}")
    print(f"  {'var':>4}  {'MATLAB neighbours':<24}{'Python neighbours':<24}same")

    mismatches = []
    for target in range(n_vars):
        pc, _ = hiton_pc(data, target, n_levels, alpha, max_k)
        python_nb = sorted(pc)
        matlab_nb = np.flatnonzero(cn_mask[target]).tolist()
        same = python_nb == matlab_nb
        if not same:
            mismatches.append((target, matlab_nb, python_nb))
        print(f"  {target:>4}  {str(matlab_nb):<24}{str(python_nb):<24}{'yes' if same else 'NO'}")

    print(f"  all variables: same neighbours {n_vars - len(mismatches)}/{n_vars}")
    assert not mismatches, f"{len(mismatches)} variables differ (var, MATLAB, Python): {mismatches[:5]}"
