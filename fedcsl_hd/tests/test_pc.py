"""Tests for the level-by-level PC skeleton search (fedcsl_hd/pc.py).

1. Small simulated graphs where the right answer is known:
   - chain    A -> B -> C : A-C must be removed at level 1, separating set (B,)
   - collider A -> C <- B : A-B must be removed at level 0, separating set ()
2. Sachs (fixture data, one client): skeleton compared with the true graph.
   There is no exact reference here, so this only prints missing/extra edges
   and checks the result is plausible.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest tests/test_pc.py -v -s
"""
import os

import numpy as np
import pytest

from fedcsl_hd.pc import pc_level, pc_skeleton

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")


def noisy_copy(rng, parent, n_states, keep=0.9):
    """Child that copies `parent` with probability `keep`, else a random state."""
    random_values = rng.integers(0, n_states, len(parent))
    return np.where(rng.random(len(parent)) < keep, parent, random_values)


def test_chain_removed_at_level_1():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 5000)
    b = noisy_copy(rng, a, 3)
    c = noisy_copy(rng, b, 3)
    data = np.column_stack([a, b, c])
    n_levels = data.max(axis=0) + 1

    skel = ~np.eye(3, dtype=bool)                                  # complete graph
    skel0, sep0 = pc_level(data, skel, 0, n_levels)
    assert skel0[0, 2], "A-C must survive level 0 (A and C are dependent)"

    skel1, sep1 = pc_level(data, skel0, 1, n_levels, sepsets=sep0)
    assert not skel1[0, 2] and not skel1[2, 0], "A-C must be removed at level 1"
    assert sep1[(0, 2)] == (1,), "separating set of A-C must be (B,)"
    assert skel1[0, 1] and skel1[1, 2], "A-B and B-C must stay"


def test_collider_removed_at_level_0():
    rng = np.random.default_rng(1)
    a = rng.integers(0, 2, 5000)
    b = rng.integers(0, 2, 5000)
    noise = rng.random(5000) < 0.1
    c = np.where(noise, rng.integers(0, 3, 5000), a + b)             # C = A + B (0, 1 or 2), 10% noise
    data = np.column_stack([a, b, c])
    n_levels = data.max(axis=0) + 1

    skel0, sep0 = pc_level(data, ~np.eye(3, dtype=bool), 0, n_levels)
    assert not skel0[0, 1], "A-B must be removed at level 0 (A and B are independent)"
    assert sep0[(0, 1)] == (), "separating set of A-B must be empty"
    assert skel0[0, 2] and skel0[1, 2], "A-C and B-C must stay"


def test_skeleton_stays_symmetric_and_only_shrinks():
    rng = np.random.default_rng(2)
    data = rng.integers(0, 3, (2000, 6))
    n_levels = data.max(axis=0) + 1
    skel = ~np.eye(6, dtype=bool)
    for level in range(3):
        new, _ = pc_level(data, skel, level, n_levels)
        assert (new == new.T).all(), "skeleton must stay symmetric"
        assert not (new & ~skel).any(), "pc_level must never add an edge"
        skel = new


@pytest.mark.skipif(not REF_DIR, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
def test_sachs_plausible():
    folder = os.path.join(REF_DIR, "sachs_3")
    data = np.load(os.path.join(folder, "round1_client2.npz"))["dataset"].astype(int) - 1
    B_true = np.load(os.path.join(folder, "true_dag.npy")) > 0
    true_skel = B_true | B_true.T
    n_vars = data.shape[1]

    skel, sepsets = pc_skeleton(data, list(range(n_vars)), data.max(axis=0) + 1)

    found = [(x, y) for x in range(n_vars) for y in range(x + 1, n_vars) if skel[x, y]]
    missing = [(x, y) for x in range(n_vars) for y in range(x + 1, n_vars) if true_skel[x, y] and not skel[x, y]]
    extra = [(x, y) for x in range(n_vars) for y in range(x + 1, n_vars) if skel[x, y] and not true_skel[x, y]]
    n_true = int(true_skel.sum() // 2)
    print(f"\nSachs client 2: true edges {n_true}, found {len(found)}, "
          f"missing {len(missing)} {missing}, extra {len(extra)} {extra}")

    assert all((x, y) in sepsets for x in range(n_vars) for y in range(x + 1, n_vars) if not skel[x, y]), \
        "every removed edge needs a separating set"
    assert len(missing) <= n_true // 2, "PC misses more than half of the true edges"
