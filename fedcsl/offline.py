"""fedcsl/offline.py — FedCSL without Flower (all clients in one process).

Same functions, same order and same data handling as the Flower version
(client_app.py round 1 / round 2, server_app.py aggregation), so it must give
exactly the same DAG on the same client data (checked in
tests/test_fedcsl_offline.py against the Flower results).

Used for experiments on small hand-made graphs, which the Flower data loading
cannot load (data-dir re-discretises, ground truth comes from the config).
"""
import numpy as np

from fedcsl.csl.calculate_weight import calculate_weight
from fedcsl.csl.hill_climb import hill_climb
from fedcsl.csl.hiton_pc import hiton_pc
from fedcsl.server_app import _force_dag_by_cycle_breaking
from fedcsl.task import (
    aggregate_neighbors,
    aggregate_orientations,
    build_tgs,
    correct_asymmetric_edges,
)


def client_round1(dataset, alpha=0.01, max_k=3):
    """Client round 1 (as _train_round1): HITON-PC for every variable + weight.

    Returns (pc_sets, weight): pc_sets[i] = set of neighbours of variable i.
    """
    n_vars = dataset.shape[1]
    n_levels = dataset.max(axis=0) + 1             # as in client_app.py

    pc_sets = []
    pvals_all = []
    for i in range(n_vars):
        pc_i, pvals_i = hiton_pc(dataset, i, n_levels, alpha, max_k)
        pc_sets.append(set(int(v) for v in pc_i))
        pvals_all.extend(np.asarray(pvals_i)[i:].tolist())   # each pair once, as client_app.py

    weight = calculate_weight(np.array(pvals_all), alpha)
    return pc_sets, weight


def run_fedcsl(client_data, alpha=0.01, max_k=3):
    """FedCSL on all clients' data; returns the final DAG (dag[i, j] = 1 means i -> j).

    client_data: list of (n_samples, n_vars) int arrays, one per client, 0-based.
    """
    n_vars = client_data[0].shape[1]

    # Round 1 (clients): neighbours + weights
    PCs_all = []
    weights = []
    for dataset in client_data:
        pc_sets, w_k = client_round1(dataset, alpha, max_k)
        PCs_all.append(pc_sets)
        weights.append(w_k)
    W = np.array(weights)

    # Round 1 (server): global skeleton (as _aggregate_round1)
    causal_adjs = aggregate_neighbors(PCs_all, W, n_vars)
    TGS = build_tgs(causal_adjs, n_vars)
    skeleton = correct_asymmetric_edges(TGS, W, PCs_all, n_vars, len(PCs_all))

    # Round 2 (clients): orient the skeleton with hill climbing
    As = []
    for dataset in client_data:
        As.append(hill_climb(dataset, skeleton))

    # Round 2 (server): weighted orientation vote + cycle breaking (as _aggregate_round2)
    dag_raw = aggregate_orientations(As, W)
    edge_support = np.zeros((n_vars, n_vars), dtype=np.float32)
    for A_k, w_k in zip(As, W):
        edge_support += (A_k > 0.5).astype(np.float32) * float(w_k)
    dag, _ = _force_dag_by_cycle_breaking(dag_raw, edge_support)
    return dag
