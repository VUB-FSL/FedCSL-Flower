"""Check the Python calculate_weight against hand-computed values and MATLAB.

Two tests:
  1. test_hand_computed: small inputs whose weight you can work out on paper.
     Runs anywhere, no fixtures needed.
  2. test_weight_matches_matlab: for every client fixture, rebuild the p-value
     vector the way FedCSL.m does and compare with MATLAB's weight.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest tests/test_calculate_weight.py -v -s

Test 2 is skipped when FEDCSL_REFERENCE_DIR is not set, and per file when the
fixture has no MATLAB weight in it.
"""
import glob
import os

import numpy as np
import pytest

from fedcsl.csl.calculate_weight import calculate_weight

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")
FILES = sorted(glob.glob(os.path.join(REF_DIR, "*", "round1_client*.npz"))) if REF_DIR else []


def test_hand_computed():
    alpha = 0.05

    # p = 1      -> independent, score (1 - alpha) / (1 - alpha) = 1
    # p = 0      -> dependent,   score 1 - 0 / alpha            = 1
    # p = alpha  -> borderline,  counts as dependent: 1 - alpha / alpha = 0
    # NaN        -> skipped
    # Mean of the three scores: (1 + 1 + 0) / 3 = 2/3
    p_values = [1, 0, alpha, np.nan]
    assert np.isclose(calculate_weight(p_values, alpha), 2 / 3)

    # All-NaN input: nothing left to average, so the weight is NaN, as in MATLAB.
    # NumPy warns about the empty mean; the test expects that warning.
    with pytest.warns(RuntimeWarning):
        weight = calculate_weight([np.nan, np.nan], alpha)
    assert np.isnan(weight)


@pytest.mark.skipif(not FILES, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
@pytest.mark.parametrize("path", FILES, ids=lambda p: os.path.relpath(p, REF_DIR))
def test_weight_matches_matlab(path):
    ref = np.load(path)
    alpha = float(ref["alpha"])
    pvals = ref["pvals"]        # row t = HITON-PC's unconditional p-values for target t
                                # (one per other variable, so n - 1 per row)

    # TODO: check the key name in fixture_log.py. If MATLAB's weight isn't logged,
    # add it there (on baseline-fixtures) and regenerate the fixtures.
    if "weight" not in ref:
        pytest.skip("fixture has no MATLAB weight; log it in fixture_log.py first")
    matlab_weight = float(ref["weight"])

    # 1. Rebuild FedCSL.m's P_Values: for each target t (0-based), keep only the
    #    pairs with later variables, so each pair is counted once.
    #    (MATLAB: P_Values = [P_Values p_values(i:end)], with i 1-based.)
    n_vars = pvals.shape[0]
    p_values = np.concatenate([pvals[t, t:] for t in range(n_vars)])

    # 2. Run the Python version.
    python_weight = calculate_weight(p_values, alpha)

    # 3. Compare. isclose, not ==: MATLAB computes the dependent case as
    #    0.5 - (p/alpha - 0.5), which can differ from 1 - p/alpha in the last digit.
    print(f"\n{os.path.relpath(path, REF_DIR)}: MATLAB {matlab_weight:.12f}  Python {python_weight:.12f}")
    assert np.isclose(python_weight, matlab_weight, rtol=0, atol=1e-10)