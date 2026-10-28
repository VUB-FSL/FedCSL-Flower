"""Tests for the full FedCSL-HD pipeline (fedcsl_hd/pipeline.py).

1. Clustering mode: small graphs get one group with "auto", PEF groups with "pef".
2. Sachs (fixture clients): all four stages with the defaults.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest fedcsl_hd/tests/test_pipeline.py -v -s
"""
import glob
import os

import numpy as np
import pytest

from fedcsl_hd.pipeline import run_fedcsl_hd
from fedcsl_hd.stage4 import is_dag

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")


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


def test_auto_mode_small_graph_one_group():
    rng = np.random.default_rng(0)
    client_data = [make_client(rng, 3000), make_client(rng, 4000), make_client(rng, 5000)]

    dag, clusters = run_fedcsl_hd(client_data)            # defaults: clustering="auto"
    print("\nauto: clusters", clusters, "arrows", [(u, v) for u in range(5) for v in range(5) if dag[u, v]])

    assert clusters == [[0, 1, 2, 3, 4]], "5 variables <= 25 -> no clustering"
    assert is_dag(dag)
    assert dag[0, 2] and dag[1, 2], "collider A -> C <- B"


def test_pef_mode_small_graph():
    rng = np.random.default_rng(0)
    client_data = [make_client(rng, 3000), make_client(rng, 4000), make_client(rng, 5000)]

    dag, clusters = run_fedcsl_hd(client_data, clustering="pef", k_max=2)
    print("\npef: clusters", clusters)

    assert len(clusters) <= 2, "k_max=2 -> at most 2 groups"
    assert is_dag(dag)


@pytest.mark.skipif(not REF_DIR, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
def test_sachs_defaults():
    folder = os.path.join(REF_DIR, "sachs_3")
    files = sorted(glob.glob(os.path.join(folder, "round1_client*.npz")))
    client_data = [np.load(f)["dataset"].astype(int) - 1 for f in files]     # 1-based -> 0-based
    B_true = np.load(os.path.join(folder, "true_dag.npy")) > 0

    dag, clusters = run_fedcsl_hd(client_data)

    n_true = int(B_true.sum())
    correct = int((dag & B_true).sum())
    reversed_ = int((dag & B_true.T & ~B_true).sum())
    print(f"\nSachs defaults: {len(clusters)} cluster(s), true arrows {n_true}, found {int(dag.sum())}, "
          f"correct direction {correct}, reversed {reversed_}, is_dag {is_dag(dag)}")

    assert len(clusters) == 1, "Sachs has 11 variables -> no clustering with auto"
    assert correct + reversed_ >= n_true // 2
