"""Check the Python G² test against the MATLAB reference outputs (fixtures).

For every variable pair, the p-value with an empty conditioning set must match
`pvals` saved from MATLAB's HITONPC_G2_plus in round1_client<k>.npz.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest tests/test_ci_tests.py -v -s

`-s` shows, per client file, MATLAB's and Python's p-values side by side for
variable 0 against all others, plus a summary over all pairs.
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


def compare_file(path):
    """Return one row (target, other, p_matlab, p_python, same) per variable pair."""
    ref = np.load(path)
    data = ref["dataset"].astype(int) - 1          # MATLAB data starts at 1
    n_levels = data.max(axis=0) + 1                # = MATLAB's ns = max(data), per client
    pvals = ref["pvals"]                           # (n_vars, n_vars - 1)
    n_vars = data.shape[1]

    rows = []
    for target in range(n_vars):
        others = [v for v in range(n_vars) if v != target]   # pvals skips the target itself
        for col, other in enumerate(others):
            # HITON-PC calls my_g2test(other, target, [], ...)
            p_python = float(g2_test(other, target, [], data, n_levels)[0])
            p_matlab = float(pvals[target, col])
            rows.append((target, other, p_matlab, p_python, same_pvalue(p_python, p_matlab)))
    return rows, float(ref["alpha"])


def print_comparison(name, rows, alpha):
    """Side-by-side table for variable 0, then a summary over all pairs."""
    print(f"\n\n{name}")
    print(f"  {'pair':>7}  {'MATLAB p':>12}  {'Python p':>12}  same")
    for target, other, p_m, p_p, same in rows:
        if target == 0:
            print(f"  {target:>3}-{other:<3}  {p_m:>12.4g}  {p_p:>12.4g}  {'yes' if same else 'NO'}")
    n_same = sum(r[4] for r in rows)
    n_decision = sum((r[2] <= alpha) == (r[3] <= alpha) for r in rows)
    print(f"  all pairs: same p-value {n_same}/{len(rows)}, same decision {n_decision}/{len(rows)}")


@pytest.mark.skipif(not FILES, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
@pytest.mark.parametrize("path", FILES, ids=lambda p: os.path.relpath(p, REF_DIR))
def test_g2_marginal_pvalues_match_matlab(path):
    rows, alpha = compare_file(path)
    print_comparison(os.path.relpath(path, REF_DIR), rows, alpha)

    mismatches = [r[:4] for r in rows if not r[4]]
    assert not mismatches, f"{len(mismatches)} p-values differ, first: {mismatches[:5]}"
