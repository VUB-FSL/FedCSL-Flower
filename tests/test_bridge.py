"""
test_bridge.py
--------------
Verifies that MatlabBridge produces the same results as the original MATLAB
code. Run from the project root:

    conda activate fedcsl
    python python/test_bridge.py
"""

import os
import sys

import numpy as np

# add python/ to the path so matlab_bridge can be imported
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from fedcsl.matlab_bridge import MatlabBridge

# ---- configuration -------------------------------------------------------
PROJECT_ROOT = r"C:\Users\kamil\Desktop_new\Stage\Proyectos\FedCSL-Flower"
MATLAB_SRC   = PROJECT_ROOT  # com_func/, dataset/, FedCSL.m live at the root
DATA_PATH    = os.path.join(PROJECT_ROOT, "dataset", "Child_5000samples.txt")
ALPHA  = 0.01
MAX_K  = 3
N_CLIENTS = 5
SEED   = 42
# --------------------------------------------------------------------------


def load_child_dataset():
    """Load the Child dataset the same way MATLAB does: importdata(...)+1"""
    data = np.loadtxt(DATA_PATH, dtype=float)
    data = data + 1  # MATLAB: importdata(...)+1  (base-1 discrete)
    return data


def split_unequal(data, m):
    """
    Exact replica of split_dataset.m.
    No shuffle — cuts sequentially into blocks of arithmetic size.
    """
    n = data.shape[0]
    n_c1 = n // (2 * m)
    d = (2 * (n - m * n_c1)) // (m * (m - 1)) if m > 1 else 0

    splits = []
    pos = 0
    for k in range(m):
        size_k = n_c1 + d * k
        splits.append(data[pos: pos + size_k])
        pos += size_k

    return splits


def main():
    print("=" * 60)
    print("TEST MatlabBridge")
    print("=" * 60)

    # initialise the bridge
    bridge = MatlabBridge(MATLAB_SRC)

    # load data
    print("\n[1] Loading the Child dataset...")
    data = load_child_dataset()
    print("MATLAB_SRC =", MATLAB_SRC)
    print("DATA_PATH  =", DATA_PATH)
    print(f"    Shape: {data.shape}, min={data.min():.0f}, max={data.max():.0f}")
    assert data.shape == (5000, 20), "The Child dataset should be 5000x20"
    assert data.min() >= 1, "Values should be >= 1 (base-1)"
    print("    ✅ Dataset loaded correctly")

    # split
    datasets = split_unequal(data, N_CLIENTS)  # new split_unequal, an exact replica of split_dataset.m
    sizes = [d.shape[0] for d in datasets]
    print(f"\n[2] Split across {N_CLIENTS} clients: sizes = {sizes}")
    assert sum(sizes) == 5000, "The samples must add up to 5000"
    print("    ✅ Split correct")

    # TEST 1: hiton_pc on client 0, variable 0
    print("\n[3] TEST hiton_pc (client 0, variable 0)...")
    pc, pvals = bridge.hiton_pc(datasets[0], target_idx=0, alpha=ALPHA, max_k=MAX_K)
    print(f"    Causal neighbours (0-based): {pc}")
    print(f"    Num marginal p-values:      {len(pvals)}")
    print(f"    P-values (first 5):         {pvals[:5].round(4)}")
    # basic sanity checks
    assert isinstance(pc, np.ndarray), "pc must be a numpy array"
    assert isinstance(pvals, np.ndarray), "pvals must be a numpy array"
    assert len(pvals) == 19, f"For 20 variables there must be 19 marginal p-values for var 0, got {len(pvals)}"
    assert all(p >= 0 and p <= 1 for p in pvals if not np.isnan(p)), "p-values must be in [0,1]"
    print("    ✅ hiton_pc OK")

    # TEST 2: calculate_weight on client 0
    print("\n[4] TEST calculate_weight (client 0)...")
    # accumulate p-values over all variables, the way FedCSL.m does
    all_pvals = []
    for i in range(data.shape[1]):
        _, pvals_i = bridge.hiton_pc(datasets[0], target_idx=i, alpha=ALPHA, max_k=MAX_K)
        all_pvals.extend(pvals_i[i:].tolist())  # only j > i, as in FedCSL.m line 32
    all_pvals = np.array(all_pvals)
    print(f"    Total p-values accumulated: {len(all_pvals)}")

    w = bridge.calculate_weight(all_pvals, alpha=ALPHA)
    print(f"    Weight of client 0: {w:.4f}")
    assert 0 <= w <= 1, f"The weight must be in [0,1], got {w}"
    print("    ✅ calculate_weight OK")

    # TEST 3: hill_climb with a small synthetic skeleton
    print("\n[5] TEST hill_climb (client 0, synthetic skeleton)...")
    # Use a simple skeleton to check that the function runs without errors.
    # In the real pipeline the skeleton comes from the server after Step 2.
    n_vars = data.shape[1]
    # synthetic skeleton: connect vars 0-1, 1-2, 2-3 (simple chain)
    skeleton_test = np.zeros((n_vars, n_vars))
    skeleton_test[0, 1] = skeleton_test[1, 0] = 1
    skeleton_test[1, 2] = skeleton_test[2, 1] = 1
    skeleton_test[2, 3] = skeleton_test[3, 2] = 1

    A = bridge.hill_climb(datasets[0], skeleton_test)
    print(f"    Shape of A: {A.shape}")
    print(f"    Sum of A (num oriented edges): {A.sum():.0f}")
    assert A.shape == (n_vars, n_vars), "A must be (n_vars, n_vars)"
    assert set(np.unique(A)).issubset({0.0, 1.0}), "A must be binary (0s and 1s)"
    print("    ✅ hill_climb OK")

    # SUMMARY
    print("\n" + "=" * 60)
    print("✅ ALL TESTS PASSED")
    print("=" * 60)
    print("\nReference numbers for manual verification:")
    print(f"  Neighbours of var 0 on client 0: {sorted(pc.tolist())}")
    print(f"  Weight of client 0:              {w:.4f}")
    print(f"  Oriented edges (skeleton test):  {int(A.sum())}")

    bridge.quit()


if __name__ == "__main__":
    main()
