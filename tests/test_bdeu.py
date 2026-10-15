"""Check the Python BDeu score against MATLAB's bdeulocalscorer (through the engine).

For every round-2 fixture file (each client's local data), and for every
variable, scores the empty parent set plus 5 random parent sets (size 1-3),
in MATLAB and in Python, and compares them.

Run (from the repo folder, MATLAB installed):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest tests/test_bdeu.py -v -s

Skipped when FEDCSL_REFERENCE_DIR is not set or MATLAB's engine is not available.
Optional: FEDCSL_MATLAB_ROOT (default C:\\Program Files\\MATLAB\\R2026b).
"""
import glob
import os

import numpy as np
import pytest

from fedcsl.csl.bdeu import bdeu_local_score

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")
FILES = sorted(glob.glob(os.path.join(REF_DIR, "*", "round2_client*.npz"))) if REF_DIR else []
MATLAB_ROOT = os.environ.get("FEDCSL_MATLAB_ROOT", r"C:\Program Files\MATLAB\R2026b")
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="module")
def eng():
    """One MATLAB engine for the whole file (same start-up as the Flower clients)."""
    try:
        import matlab  # noqa: F401
        from fedcsl.matlab_bridge import MatlabBridge
    except ImportError:
        pytest.skip("MATLAB engine not installed")
    bridge = MatlabBridge(PROJECT_ROOT, matlab_root=MATLAB_ROOT, label="test")
    yield bridge._eng
    bridge.quit()


@pytest.mark.skipif(not FILES, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
@pytest.mark.parametrize("path", FILES, ids=lambda p: os.path.relpath(p, REF_DIR))
def test_bdeu_matches_matlab(eng, path):
    import matlab

    data_1 = np.load(path)["dataset"].astype(int)   # values start at 1, as MATLAB uses them
    data = data_1 - 1                                # 0-based for Python
    n_levels = data.max(axis=0) + 1                  # = MATLAB's max(dataset)
    n_vars = data.shape[1]

    # MATLAB scorer on the same data, exactly as fedcsl_orient_local.m builds it
    eng.workspace["D"] = matlab.double(data_1.tolist())
    eng.eval("S = bdeulocalscorer(D, max(D));", nargout=0)

    rng = np.random.default_rng(0)
    worst, n_cases = 0.0, 0
    for target in range(n_vars):
        others = [v for v in range(n_vars) if v != target]
        parent_sets = [[]] + [sorted(rng.choice(others, rng.integers(1, 4), replace=False).tolist())
                              for _ in range(5)]
        for parents in parent_sets:
            ml_parents = " ".join(str(p + 1) for p in parents)          # MATLAB is 1-based
            eng.eval(f"s = S.loglocalscore({target + 1}, [{ml_parents}]);", nargout=0)
            matlab_score = float(eng.workspace["s"])
            python_score = bdeu_local_score(data, target, parents, n_levels)

            diff = abs(matlab_score - python_score)
            worst, n_cases = max(worst, diff), n_cases + 1
            assert np.isclose(python_score, matlab_score, rtol=1e-10, atol=1e-8), (
                f"var {target}, parents {parents}: MATLAB {matlab_score}, Python {python_score}")

    print(f"\n{os.path.relpath(path, REF_DIR)}: {n_cases} scores, largest difference {worst:.2e}")
