"""Check the Python G² test against the MATLAB reference outputs (fixtures).

For every variable pair, the p-value with an empty conditioning set must match
`pvals` saved from MATLAB's HITONPC_G2_plus in round1_client<k>.npz.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest tests/test_ci_tests.py -v

Skipped when FEDCSL_REFERENCE_DIR is not set.
"""
import glob
import os

import numpy as np
import pytest

from fedcsl.csl.ci_tests import g2_test

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")
FILES = sorted(glob.glob(os.path.join(REF_DIR, "*", "round1_client*.npz"))) if REF_DIR else []


def same_pvalue(p_python, p_matlab):
    """Equal up to rounding. Below 1e-10 both just count as 'zero': only p < alpha matters there."""
    if np.isnan(p_python) or np.isnan(p_matlab):
        return np.isnan(p_python) and np.isnan(p_matlab)
    if p_python < 1e-10 and p_matlab < 1e-10:
        return True
    return np.isclose(p_python, p_matlab, rtol=1e-6, atol=1e-12)


@pytest.mark.skipif(not FILES, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
@pytest.mark.parametrize("path", FILES, ids=lambda p: os.path.relpath(p, REF_DIR))
def test_g2_marginal_pvalues_match_matlab(path):
    ref = np.load(path)
    data = ref["dataset"].astype(int) - 1          # MATLAB data starts at 1
    n_levels = data.max(axis=0) + 1                # = MATLAB's ns = max(data), per client
    pvals = ref["pvals"]                           # (n_vars, n_vars - 1)
    n_vars = data.shape[1]

    mismatches = []
    for target in range(n_vars):
        others = [v for v in range(n_vars) if v != target]   # pvals skips the target itself
        for col, other in enumerate(others):
            # HITON-PC calls my_g2test(other, target, [], ...)
            p, _ = g2_test(other, target, [], data, n_levels)
            if not same_pvalue(p, pvals[target, col]):
                mismatches.append((target, other, p, pvals[target, col]))

    assert not mismatches, f"{len(mismatches)} p-values differ, first: {mismatches[:5]}"
