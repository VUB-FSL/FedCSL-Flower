"""Tests for FedCSL-HD stage 2 (fedcsl_hd/stage2.py).

1. Small simulated data, 2 clusters: no edge may ever appear between clusters,
   and the chain inside a cluster is found like plain PC would.
2. Sachs (fixture clients, one cluster with all variables): plausible skeleton.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest fedcsl_hd/tests/test_stage2.py -v -s
"""
import glob
import os

import numpy as np
import pytest

from fedcsl_hd.stage2 import cluster_start_skeleton, run_stage2

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")


def noisy_copy(rng, parent, n_states, keep=0.9):
    """Child that copies `parent` with probability `keep`, else a random state."""
    random_values = rng.integers(0, n_states, len(parent))
    return np.where(rng.random(len(parent)) < keep, parent, random_values)


def make_client(rng, n_samples):
    """Chain A -> B -> C (variables 0, 1, 2) and chain D -> E (variables 3, 4)."""
    a = rng.integers(0, 3, n_samples)
    b = noisy_copy(rng, a, 3)
    c = noisy_copy(rng, b, 3)
    d = rng.integers(0, 3, n_samples)
    e = noisy_copy(rng, d, 3)
    return np.column_stack([a, b, c, d, e])


def test_start_skeleton():
    skel = cluster_start_skeleton([[0, 1, 2], [3, 4]], 5)
    assert skel[0, 1] and skel[1, 2] and skel[0, 2] and skel[3, 4], "complete inside clusters"
    assert not skel[0, 3] and not skel[2, 4], "no edges between clusters"
    assert not np.diag(skel).any(), "no self-loops"


def test_two_clusters_chain():
    rng = np.random.default_rng(0)
    client_data = [make_client(rng, 3000), make_client(rng, 4000), make_client(rng, 5000)]
    clusters = [[0, 1, 2], [3, 4]]

    skel, sepsets_per_client = run_stage2(client_data, clusters)

    assert (skel == skel.T).all(), "skeleton must be symmetric"
    start = cluster_start_skeleton(clusters, 5)
    assert not (skel & ~start).any(), "stage 2 must never add an edge (e.g. between clusters)"
    assert skel[0, 1] and skel[1, 2] and skel[3, 4], "true edges must stay"
    assert not skel[0, 2], "A-C must be removed (A and C independent given B)"
    for sepsets in sepsets_per_client:
        assert sepsets.get((0, 2)) == (1,), "each client separates A-C with (B,)"


@pytest.mark.skipif(not REF_DIR, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
def test_sachs_plausible():
    folder = os.path.join(REF_DIR, "sachs_3")
    files = sorted(glob.glob(os.path.join(folder, "round1_client*.npz")))
    client_data = [np.load(f)["dataset"].astype(int) - 1 for f in files]     # 1-based -> 0-based
    B_true = np.load(os.path.join(folder, "true_dag.npy")) > 0
    true_skel = B_true | B_true.T
    n_vars = client_data[0].shape[1]

    skel, sepsets_per_client = run_stage2(client_data, [list(range(n_vars))])

    pairs = [(x, y) for x in range(n_vars) for y in range(x + 1, n_vars)]
    missing = [p for p in pairs if true_skel[p] and not skel[p]]
    extra = [p for p in pairs if skel[p] and not true_skel[p]]
    n_true = int(true_skel.sum() // 2)
    print(f"\nSachs, {len(files)} clients: true edges {n_true}, found {int(skel.sum() // 2)}, "
          f"missing {len(missing)} {missing}, extra {len(extra)} {extra}")

    assert (skel == skel.T).all()
    assert len(missing) <= n_true // 2, "stage 2 misses more than half of the true edges"
