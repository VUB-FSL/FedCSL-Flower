"""Tests for FedCSL-HD stage 3 (fedcsl_hd/stage3.py).

1. Small helpers and each part on hand-made inputs.
2. Simulated data, 2 clusters with one true edge BETWEEN them: stage 2 cannot
   find it, stage 3 must add it back.
3. Sachs (fixture clients): stages 1 -> 2 -> 3 chained, plausible skeleton.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest fedcsl_hd/tests/test_stage3.py -v -s
"""
import glob
import os

import numpy as np
import pytest

from fedcsl_hd.stage1 import pef_cluster, run_stage1
from fedcsl_hd.stage2 import run_stage2
from fedcsl_hd.stage3 import (boundary_points, candidate_nodes, client_conflict_vote,
                              client_global_skeleton, cluster_labels, neighbours,
                              repair_conflicts, run_stage3, vote_matrix)

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")


def make_skeleton(n_vars, edges):
    """Symmetric boolean skeleton from a list of (u, v) edges."""
    skel = np.zeros((n_vars, n_vars), dtype=bool)
    for u, v in edges:
        skel[u, v] = True
        skel[v, u] = True
    return skel


def noisy_copy(rng, parent, n_states, keep=0.9):
    """Child that copies `parent` with probability `keep`, else a random state."""
    random_values = rng.integers(0, n_states, len(parent))
    return np.where(rng.random(len(parent)) < keep, parent, random_values)


def make_client(rng, n_samples):
    """A -> C <- B, C -> D -> E   (A=0, B=1, C=2, D=3, E=4).

    C copies A or B (45% each), else random, so it depends on both.
    With clusters [[0, 1, 2], [3, 4]] the edge C - D is BETWEEN the clusters.
    """
    a = rng.integers(0, 3, n_samples)
    b = rng.integers(0, 3, n_samples)
    pick = rng.random(n_samples)
    c = np.where(pick < 0.45, a, np.where(pick < 0.9, b, rng.integers(0, 3, n_samples)))
    d = noisy_copy(rng, c, 3)
    e = noisy_copy(rng, d, 3)
    return np.column_stack([a, b, c, d, e])


# ---------------------------------------------------------------------------
# Helpers and parts
# ---------------------------------------------------------------------------

def test_cluster_labels():
    assert cluster_labels([[0, 2], [1, 3]], 4) == [0, 1, 0, 1]


def test_neighbours_and_candidates():
    skel = make_skeleton(4, [(0, 1), (1, 2)])
    assert neighbours(skel, 1) == [0, 2]
    assert candidate_nodes(skel) == [1], "only variable 1 has >= 2 neighbours"


def test_boundary_points_vote():
    labels = [0, 0, 1]
    # client 0 (big): neighbour of 0 is 2 (other cluster) -> +w
    # client 1 (small): neighbour of 0 is 1 (same cluster) -> -w
    all_pc_sets = [{0: [2]}, {0: [1]}]
    assert boundary_points([0], all_pc_sets, labels, [10000, 10]) == [0]
    assert boundary_points([0], all_pc_sets, labels, [10, 10000]) == []


def test_client_global_skeleton_only_adds_row():
    skel = make_skeleton(3, [(0, 1)])
    result = client_global_skeleton(skel, [1], {1: [0, 2]})
    assert result[1, 2], "boundary point row gets its new neighbour"
    assert not result[2, 1], "the other direction is not added"
    assert not skel[1, 2], "the input skeleton is not changed"


def test_vote_matrix():
    a = make_skeleton(2, [(0, 1)])
    b = np.zeros((2, 2), dtype=bool)
    totals = vote_matrix([a, b], [10000, 10])
    assert totals[0, 1] > 0, "the bigger client has the edge"
    assert totals[0, 0] == 0, "diagonal untouched"


def test_client_conflict_vote():
    # common neighbour 2 is in the sepset of (0, 1) -> vote against
    assert not client_conflict_vote(0, 1, [2, 3], [2], {(0, 1): (2,)})
    # no sepset -> vote for the edge
    assert client_conflict_vote(0, 1, [2], [2], {})


def test_repair_conflicts_cases():
    skel = make_skeleton(3, [])
    totals = np.zeros((3, 3))
    totals[0, 1] = totals[1, 0] = 5          # both directions -> edge
    totals[0, 2] = 5                         # one direction -> conflict
    totals[2, 0] = -5
    all_pc_sets = [{0: [2]}]                 # 0 is a boundary point
    final = repair_conflicts(totals, skel, [0], all_pc_sets, [{}], [100])
    assert final[0, 1] and final[1, 0], "agreed edge kept"
    assert final[0, 2] and final[2, 0], "conflict without sepset kept (symmetric)"
    assert not final[1, 2], "edge rejected in both directions"


# ---------------------------------------------------------------------------
# Edge between clusters
# ---------------------------------------------------------------------------

def test_edge_between_clusters_is_found():
    rng = np.random.default_rng(0)
    client_data = [make_client(rng, 3000), make_client(rng, 4000), make_client(rng, 5000)]
    clusters = [[0, 1, 2], [3, 4]]

    skeleton, sepsets = run_stage2(client_data, clusters)
    assert not skeleton[2, 3], "stage 2 cannot find C - D (different clusters)"

    final = run_stage3(client_data, clusters, skeleton, sepsets)
    true_skel = make_skeleton(5, [(0, 2), (1, 2), (2, 3), (3, 4)])
    print("\nstage 3 edges:", [(u, v) for u in range(5) for v in range(u + 1, 5) if final[u, v]])

    assert (final == final.T).all(), "final skeleton must be symmetric"
    assert final[2, 3], "C - D between the clusters must be added"
    assert (final == true_skel).all(), "exactly the true skeleton"


# ---------------------------------------------------------------------------
# Sachs: stages 1 -> 2 -> 3
# ---------------------------------------------------------------------------

def pef_cluster_k2(data):
    """PEF clustering with at most 2 clusters (needed for small graphs)."""
    return pef_cluster(data, k_max=2)


@pytest.mark.skipif(not REF_DIR, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
def test_sachs_stages_1_2_3():
    folder = os.path.join(REF_DIR, "sachs_3")
    files = sorted(glob.glob(os.path.join(folder, "round1_client*.npz")))
    client_data = [np.load(f)["dataset"].astype(int) - 1 for f in files]     # 1-based -> 0-based
    B_true = np.load(os.path.join(folder, "true_dag.npy")) > 0
    true_skel = B_true | B_true.T
    n_vars = client_data[0].shape[1]

    clusters = run_stage1(client_data, cluster_fn=pef_cluster_k2, clustering="pef")
    skeleton, sepsets = run_stage2(client_data, clusters)
    final = run_stage3(client_data, clusters, skeleton, sepsets)

    pairs = [(x, y) for x in range(n_vars) for y in range(x + 1, n_vars)]
    n_true = int(true_skel.sum() // 2)
    for name, skel in [("stage 2", skeleton), ("stage 3", final)]:
        missing = [p for p in pairs if true_skel[p] and not skel[p]]
        extra = [p for p in pairs if skel[p] and not true_skel[p]]
        print(f"\nSachs {name}: clusters {clusters}, true {n_true}, found {int(skel.sum() // 2)}, "
              f"missing {len(missing)} {missing}, extra {len(extra)} {extra}")

    assert (final == final.T).all()
    missing_final = [p for p in pairs if true_skel[p] and not final[p]]
    assert len(missing_final) <= n_true // 2, "stage 3 misses more than half of the true edges"
