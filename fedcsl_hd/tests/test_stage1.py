"""Tests for FedCSL-HD stage 1 (fedcsl_hd/stage1.py).

1. Server side: weight matrix (Eq. 1) and unified clusters on hand-made labels.
2. Client side: PEF clustering finds the two independent groups of a small
   simulated dataset (with k_max=2), and gives only singletons with the
   default k_max when there are fewer than 20 variables.
3. Sachs (fixture clients): every variable ends up in exactly one cluster.
4. Fast distance: fast_mutual_info_distance gives exactly the same matrix as
   mutual_info_distance (sklearn), including its special cases, and the same
   PEF clusters.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest fedcsl_hd/tests/test_stage1.py -v -s
"""
import glob
import os

import numpy as np
import pytest

from fedcsl_hd.aggregate_server import client_weight
from fedcsl_hd.stage1 import (fast_mutual_info_distance, mutual_info_distance, pef_cluster,
                              run_stage1, unified_clusters, weight_matrix)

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


def pef_cluster_k2(data):
    """PEF clustering with at most 2 clusters (needed for small graphs)."""
    return pef_cluster(data, k_max=2)


def check_partition(clusters, n_vars):
    """Every variable must appear in exactly one cluster."""
    all_vars = []
    for cluster in clusters:
        for v in cluster:
            all_vars.append(v)
    assert sorted(all_vars) == list(range(n_vars)), "each variable exactly once"


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------

def test_weight_matrix():
    w = client_weight(100)
    wm = weight_matrix([0, 0, 1], 100)
    assert wm[0, 1] == w and wm[1, 0] == w, "same cluster -> +w"
    assert wm[0, 2] == -w and wm[1, 2] == -w, "different clusters -> -w"
    assert not np.diag(wm).any(), "diagonal is 0"


def test_unified_all_clients_agree():
    labels = [0, 0, 1, 1, 2]
    clusters = unified_clusters([labels, labels, labels], [100, 200, 300])
    assert clusters == [[0, 1], [2, 3], [4]]


def test_unified_weighted_vote():
    # the big client says 0 and 1 together, the small client says apart
    clusters = unified_clusters([[0, 0], [0, 1]], [10000, 10])
    assert clusters == [[0, 1]], "the client with more data wins"


# ---------------------------------------------------------------------------
# Client side (PEF)
# ---------------------------------------------------------------------------

def test_pef_two_groups():
    rng = np.random.default_rng(0)
    labels = pef_cluster_k2(make_client(rng, 5000))
    assert labels[0] == labels[1] == labels[2], "A, B, C together"
    assert labels[3] == labels[4], "D, E together"
    assert labels[0] != labels[3], "the two chains in different clusters"


def test_pef_small_graph_default_gives_singletons():
    # fewer than 20 variables: 0.05 * p < 1, so every singleton is "big"
    rng = np.random.default_rng(0)
    labels = pef_cluster(make_client(rng, 5000))
    assert len(set(labels)) == 5, "default k_max on 5 variables -> 5 singletons"


def test_run_stage1_two_groups():
    rng = np.random.default_rng(0)
    client_data = [make_client(rng, 3000), make_client(rng, 4000), make_client(rng, 5000)]
    clusters = run_stage1(client_data, cluster_fn=pef_cluster_k2, clustering="pef")
    check_partition(clusters, 5)
    assert clusters == [[0, 1, 2], [3, 4]]


# ---------------------------------------------------------------------------
# Sachs
# ---------------------------------------------------------------------------

@pytest.mark.skipif(not REF_DIR, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
def test_sachs_partition():
    folder = os.path.join(REF_DIR, "sachs_3")
    files = sorted(glob.glob(os.path.join(folder, "round1_client*.npz")))
    client_data = [np.load(f)["dataset"].astype(int) - 1 for f in files]     # 1-based -> 0-based
    n_vars = client_data[0].shape[1]

    clusters = run_stage1(client_data, cluster_fn=pef_cluster_k2, clustering="pef")
    print(f"\nSachs, {len(files)} clients, k_max=2: {len(clusters)} clusters {clusters}")

    check_partition(clusters, n_vars)


# ---------------------------------------------------------------------------
# Fast distance (same result as sklearn, much faster)
# ---------------------------------------------------------------------------

def make_mixed_data(rng, n_samples):
    """Columns that cover the tricky cases: constant, copy, dependent, gaps in codes."""
    a = rng.integers(0, 3, n_samples)
    b = noisy_copy(rng, a, 3)               # depends on a
    c = a.copy()                            # identical to a
    d = np.zeros(n_samples, dtype=int)      # constant
    e = np.full(n_samples, 2)               # constant, other value
    f = rng.integers(0, 4, n_samples) + 3   # codes 3..6 (gap: no 0, 1, 2)
    g = rng.integers(0, 2, n_samples)       # independent
    return np.column_stack([a, b, c, d, e, f, g])


def test_fast_nmi_equals_sklearn():
    rng = np.random.default_rng(0)
    for n_samples in [50, 500, 3000]:
        data = make_mixed_data(rng, n_samples)
        old = mutual_info_distance(data)
        new = fast_mutual_info_distance(data)
        assert np.array_equal(old, new), f"exactly equal to sklearn ({n_samples} samples)"


def test_fast_nmi_special_cases():
    rng = np.random.default_rng(0)
    D = fast_mutual_info_distance(make_mixed_data(rng, 1000))
    assert D[0, 2] == 0.0, "identical columns -> distance 0"
    assert D[3, 4] == 0.0, "both constant -> NMI 1 -> distance 0 (as sklearn)"
    assert D[0, 3] == 1.0, "one constant -> NMI 0 -> distance 1 (as sklearn)"
    assert not np.diag(D).any(), "diagonal is 0"
    assert np.array_equal(D, D.T), "symmetric"


def test_fast_nmi_same_clusters():
    rng = np.random.default_rng(0)
    data = make_client(rng, 5000)
    labels_old = pef_cluster(data, distance_fn=mutual_info_distance, k_max=2)
    labels_new = pef_cluster(data, distance_fn=fast_mutual_info_distance, k_max=2)
    assert labels_old == labels_new, "same PEF clusters with both distances"
