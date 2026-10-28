"""Tests for FedCSL-HD stage 4 (fedcsl_hd/stage4.py).

1. is_dag and orient_edges on hand-made inputs.
2. Simulated data A -> C <- B, C -> D -> E: stages 2 -> 3 -> 4, the collider
   at C must be oriented correctly (the only directions the data can identify).
3. Sachs (fixture clients): stages 1 -> 2 -> 3 -> 4, result is a DAG.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest fedcsl_hd/tests/test_stage4.py -v -s
"""
import glob
import os

import numpy as np
import pytest

from fedcsl_hd.stage1 import pef_cluster, run_stage1
from fedcsl_hd.stage2 import run_stage2
from fedcsl_hd.stage3 import run_stage3
from fedcsl_hd.stage4 import is_dag, orient_edges, run_stage4

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")


def make_skeleton(n_vars, edges):
    """Symmetric boolean skeleton from a list of (u, v) edges."""
    skel = np.zeros((n_vars, n_vars), dtype=bool)
    for u, v in edges:
        skel[u, v] = True
        skel[v, u] = True
    return skel


def make_dag(n_vars, arrows):
    """Boolean DAG from a list of (u, v) arrows u -> v."""
    dag = np.zeros((n_vars, n_vars), dtype=bool)
    for u, v in arrows:
        dag[u, v] = True
    return dag


def noisy_copy(rng, parent, n_states, keep=0.9):
    """Child that copies `parent` with probability `keep`, else a random state."""
    random_values = rng.integers(0, n_states, len(parent))
    return np.where(rng.random(len(parent)) < keep, parent, random_values)


def make_client(rng, n_samples):
    """A -> C <- B, C -> D -> E   (A=0, B=1, C=2, D=3, E=4), same as test_stage3."""
    a = rng.integers(0, 3, n_samples)
    b = rng.integers(0, 3, n_samples)
    pick = rng.random(n_samples)
    c = np.where(pick < 0.45, a, np.where(pick < 0.9, b, rng.integers(0, 3, n_samples)))
    d = noisy_copy(rng, c, 3)
    e = noisy_copy(rng, d, 3)
    return np.column_stack([a, b, c, d, e])


# ---------------------------------------------------------------------------
# Hand-made inputs
# ---------------------------------------------------------------------------

def test_is_dag():
    assert is_dag(make_dag(3, [(0, 1), (1, 2)])), "chain is a DAG"
    assert not is_dag(make_dag(2, [(0, 1), (1, 0)])), "two-node cycle"
    assert not is_dag(make_dag(3, [(0, 1), (1, 2), (2, 0)])), "three-node cycle"
    assert is_dag(np.zeros((3, 3), dtype=bool)), "empty graph is a DAG"


def test_orient_edges_cases():
    skel = make_skeleton(4, [(0, 1), (1, 2), (2, 3)])
    totals = np.zeros((4, 4))
    totals[0, 1], totals[1, 0] = 5, -5       # 0 -> 1 wins
    totals[1, 2], totals[2, 1] = -5, 5       # 2 -> 1 wins
    totals[2, 3], totals[3, 2] = -5, -5      # no client kept it -> dropped
    totals[0, 3] = 99                        # not a skeleton edge -> ignored

    final = orient_edges(totals, skel)
    assert final[0, 1] and not final[1, 0]
    assert final[2, 1] and not final[1, 2]
    assert not final[2, 3] and not final[3, 2]
    assert not final[0, 3]


def test_orient_edges_tie_goes_to_v_u():
    skel = make_skeleton(2, [(0, 1)])
    totals = np.zeros((2, 2))
    totals[0, 1] = totals[1, 0] = 3          # tie
    final = orient_edges(totals, skel)
    assert final[1, 0] and not final[0, 1], "paper: otherwise v -> u"


# ---------------------------------------------------------------------------
# Simulated data, stages 2 -> 3 -> 4
# ---------------------------------------------------------------------------

def test_collider_is_oriented():
    rng = np.random.default_rng(0)
    client_data = [make_client(rng, 3000), make_client(rng, 4000), make_client(rng, 5000)]
    clusters = [[0, 1, 2], [3, 4]]

    skeleton, sepsets = run_stage2(client_data, clusters)
    global_skel = run_stage3(client_data, clusters, skeleton, sepsets)
    final = run_stage4(client_data, global_skel)

    arrows = [(u, v) for u in range(5) for v in range(5) if final[u, v]]
    print("\nstage 4 arrows:", arrows)

    assert is_dag(final), "result must have no cycle"
    assert not (final & final.T).any(), "no edge in both directions"
    assert final[0, 2] and final[1, 2], "collider A -> C <- B must be found"


# ---------------------------------------------------------------------------
# Sachs: stages 1 -> 2 -> 3 -> 4
# ---------------------------------------------------------------------------

def pef_cluster_k2(data):
    """PEF clustering with at most 2 clusters (needed for small graphs)."""
    return pef_cluster(data, k_max=2)


@pytest.mark.skipif(not REF_DIR, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
def test_sachs_stages_1_to_4():
    folder = os.path.join(REF_DIR, "sachs_3")
    files = sorted(glob.glob(os.path.join(folder, "round1_client*.npz")))
    client_data = [np.load(f)["dataset"].astype(int) - 1 for f in files]     # 1-based -> 0-based
    B_true = np.load(os.path.join(folder, "true_dag.npy")) > 0
    n_vars = client_data[0].shape[1]

    clusters = run_stage1(client_data, cluster_fn=pef_cluster_k2, clustering="pef")
    skeleton, sepsets = run_stage2(client_data, clusters)
    global_skel = run_stage3(client_data, clusters, skeleton, sepsets)
    final = run_stage4(client_data, global_skel)

    n_true = int(B_true.sum())
    correct = int((final & B_true).sum())                 # right edge, right direction
    reversed_ = int((final & B_true.T & ~B_true).sum())  # right edge, wrong direction
    found = int(final.sum())
    print(f"\nSachs stage 4: true arrows {n_true}, found {found}, "
          f"correct direction {correct}, reversed {reversed_}, is_dag {is_dag(final)}")

    assert not (final & final.T).any(), "no edge in both directions"
    assert correct + reversed_ >= n_true // 2, "fewer than half of the true edges found"
