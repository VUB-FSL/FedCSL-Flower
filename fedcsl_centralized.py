"""
fedcsl_centralized.py
---------------------
Python equivalent of FedCSL.m — everything in one process, no Flower.
Useful to verify that the Python aggregation logic reproduces the results of
the original MATLAB code before federating.

Run from the project root:
    conda activate fedcsl
    python fedcsl_centralized.py
"""

import time

import numpy as np

from fedcsl.matlab_bridge import MatlabBridge

# ── configuration ────────────────────────────────────────────────────────────
PROJECT_ROOT = r"C:\Users\kamil\Desktop_new\Stage\Proyectos\FedCSL-Flower"
DATA_PATH    = PROJECT_ROOT + r"\dataset\Child_5000samples.txt"
GRAPH_PATH   = PROJECT_ROOT + r"\dataset\Child_graph.txt"
ALPHA        = 0.01
MAX_K        = 3
N_CLIENTS    = 5
SEED         = 42
# ─────────────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════
# Data utilities
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    data         = np.loadtxt(DATA_PATH,  dtype=float) + 1  # base-1 like MATLAB
    ground_truth = np.loadtxt(GRAPH_PATH, dtype=float)
    return data, ground_truth


def split_unequal(data, m, seed=42):
    """Eq. (11) of the paper — same logic as split_dataset.m"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(data.shape[0])
    data = data[idx]

    n    = data.shape[0]
    n_c1 = n // (2 * m)
    step = 2 * (n - m * n_c1) // (m * (m - 1)) if m > 1 else 0

    splits, pos = [], 0
    for k in range(m):
        size_k = n_c1 + step * k
        splits.append(data[pos: pos + size_k])
        pos += size_k
    if pos < n:                          # leftover samples go to the last client
        splits[-1] = np.vstack([splits[-1], data[pos:]])
    return splits


# ══════════════════════════════════════════════════════════════════════════════
# SERVER-SIDE aggregation logic (pure Python, no MATLAB)
# Equivalent to lines 40-71 of FedCSL.m
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_neighbors(PCs, W, n_vars):
    """
    Steps 1-3 and 1-4: determine the optimal set of causal neighbours for each
    variable through weighted aggregation across clients.

    PCs   : list of lists — PCs[k][i] = array of neighbours of var i on client k
    W     : array (m,) of client weights
    n_vars: number of variables

    Returns
    -------
    causal_adjs : list of n_vars arrays, each holding the neighbour indices
    """
    causal_adjs = []
    for var in range(n_vars):
        # Step 1-3: optimal number of neighbours (weighted vote)
        vec2num = np.zeros(n_vars)          # index = number of neighbours
        for k, pc_k in enumerate(PCs):
            n_neighbors = len(pc_k[var])
            vec2num[n_neighbors] += W[k]
        num_adj = int(np.argmax(vec2num))   # count with the highest accumulated weight

        # Step 1-4: which variables are neighbours (weighted vote)
        vec2var = np.zeros(n_vars)
        for k, pc_k in enumerate(PCs):
            for v in pc_k[var]:
                vec2var[v] += W[k]
        top = np.argsort(-vec2var)[:num_adj]
        causal_adjs.append(top)

    return causal_adjs


def build_tgs(causal_adjs, n_vars):
    """Build the Tentative Global Skeleton from causal_adjs."""
    TGS = np.zeros((n_vars, n_vars))
    for var, neighbors in enumerate(causal_adjs):
        for nb in neighbors:
            TGS[var, nb] = 1
    return TGS


def correct_asymmetric_edges(TGS, W, PCs, n_vars, m):
    """
    Step 2 — Eq. (7) and (8): correct asymmetric edges in the TGS.
    Equivalent to TGS2skeleton.m
    """
    skeleton = TGS.copy()

    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if TGS[i, j] == TGS[j, i]:
                continue                   # symmetric — nothing to correct

            # asymmetric edge: compute the score across all clients
            score = 0.0
            for k in range(m):
                i_in_j = j in PCs[k][i]   # j is a neighbour of i on client k
                j_in_i = i in PCs[k][j]   # i is a neighbour of j on client k

                if i_in_j and j_in_i:
                    score += W[k] * 2
                elif not i_in_j and not j_in_i:
                    score += W[k] * (-2)
                # mixed case: contributes 0

            if score >= 0:
                skeleton[i, j] = skeleton[j, i] = 1
            else:
                skeleton[i, j] = skeleton[j, i] = 0

    return skeleton


def aggregate_orientations(As, W):
    """
    Step 3 server-side — Eq. (9) and (10):
    combine each client's oriented adjacency matrices.
    """
    As_avg = sum(A * w for A, w in zip(As, W))

    n_vars = As_avg.shape[0]
    dag = np.zeros((n_vars, n_vars))

    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if As_avg[i, j] == 0 and As_avg[j, i] == 0:
                continue                   # no edge
            if As_avg[i, j] >= As_avg[j, i]:
                dag[i, j] = 1             # i → j
            else:
                dag[j, i] = 1             # j → i

    return dag


# ══════════════════════════════════════════════════════════════════════════════
# Evaluation
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(dag, ground_truth):
    """
    Compute SHD, F1, precision and recall by comparing dag with ground_truth.
    Both matrices are (n_vars x n_vars) with 0/1 values.
    """
    n = dag.shape[0]
    tp = fp = fn = 0
    shd = 0

    for i in range(n):
        for j in range(i + 1, n):
            pred_edge  = dag[i, j] or dag[j, i]
            true_edge  = ground_truth[i, j] or ground_truth[j, i]
            pred_ij    = dag[i, j]
            pred_ji    = dag[j, i]
            true_ij    = ground_truth[i, j]
            true_ji    = ground_truth[j, i]

            if true_edge and pred_edge:
                tp += 1
                # wrong direction = reverse (+1 SHD)
                if pred_ij != true_ij or pred_ji != true_ji:
                    shd += 1
            elif true_edge and not pred_edge:
                fn  += 1
                shd += 1   # missing edge
            elif not true_edge and pred_edge:
                fp  += 1
                shd += 1   # extra edge

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = (2 * precision * recall / (precision + recall)
                 if (precision + recall) > 0 else 0.0)

    return {"SHD": shd, "F1": f1, "precision": precision, "recall": recall}


# ══════════════════════════════════════════════════════════════════════════════
# Main pipeline — direct equivalent of FedCSL.m
# ══════════════════════════════════════════════════════════════════════════════

def fedcsl_centralized(datasets, bridge, alpha=0.01, max_k=3):
    """
    Run the full FedCSL algorithm in a single process.
    Structure kept identical to FedCSL.m to make verification easier.
    """
    m      = len(datasets)
    n_vars = datasets[0].shape[1]

    t0 = time.time()

    # ── Step 1-1 + 1-2: each client runs HITON-PC and computes its weight ────
    print(f"\n[Step 1] Federated Causal Neighbor Learning ({m} clients)...")
    PCs = []   # PCs[k][i] = causal neighbours of var i on client k
    W   = np.zeros(m)

    for k, dataset in enumerate(datasets):
        pvals_all = []
        pc_k = []

        for i in range(n_vars):
            pc_i, pvals_i = bridge.hiton_pc(dataset, i, alpha, max_k)
            pc_k.append(set(pc_i.tolist()))
            # accumulate only j > i, same as FedCSL.m line 32
            pvals_all.extend(pvals_i[i:].tolist())

        PCs.append(pc_k)
        W[k] = bridge.calculate_weight(np.array(pvals_all), alpha)
        print(f"  Client {k}: {dataset.shape[0]} samples, weight={W[k]:.4f}")

    print(f"  Weights: {np.round(W, 4)}")

    # ── Steps 1-3, 1-4, Step 2: server-side aggregation (pure Python) ────────
    print("\n[Step 2] Federated Global Skeleton Construction...")
    causal_adjs = aggregate_neighbors(PCs, W, n_vars)
    TGS         = build_tgs(causal_adjs, n_vars)
    skeleton    = correct_asymmetric_edges(TGS, W, PCs, n_vars, m)
    n_edges     = int(skeleton.sum() / 2)
    print(f"  Skeleton: {n_edges} edges")

    # ── Step 3: each client orients with hill-climbing, server aggregates ────
    print("\n[Step 3] Federated Skeleton Orientation...")
    As = []
    for k, dataset in enumerate(datasets):
        A_k = bridge.hill_climb(dataset, skeleton)
        As.append(A_k)
        print(f"  Client {k}: {int(A_k.sum())} oriented edges")

    dag = aggregate_orientations(As, W)

    elapsed = time.time() - t0
    return dag, elapsed


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
# new split, to replicate MATLAB's split_dataset.m exactly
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
    print("Centralized FedCSL — verification against the MATLAB baseline")
    print("=" * 60)

    # load data
    data, ground_truth = load_data()
    datasets = split_unequal(data, N_CLIENTS)  # new split_unequal, an exact replica of split_dataset.m
    print(f"\nDataset: Child {data.shape}, clients: {N_CLIENTS}, seed: {SEED}")

    # initialise the bridge
    bridge = MatlabBridge(PROJECT_ROOT)

    # run the pipeline
    dag, elapsed = fedcsl_centralized(datasets, bridge, ALPHA, MAX_K)

    # evaluate
    metrics = evaluate(dag, ground_truth)

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"  SHD       = {metrics['SHD']}")
    print(f"  F1        = {metrics['F1']:.4f}")
    print(f"  Precision = {metrics['precision']:.4f}")
    print(f"  Recall    = {metrics['recall']:.4f}")
    print(f"  Time      = {elapsed:.4f} s")

    print("\n" + "=" * 60)
    print("MATLAB BASELINE (reference):")
    print("  SHD=3, F1=0.9167, Precision=0.9565, Recall=0.8800")
    print("=" * 60)

    # automatic verification
    if metrics['SHD'] == 3 and abs(metrics['F1'] - 0.9167) < 0.001:
        print("\n✅ REPLICATION SUCCESSFUL — numbers match MATLAB")
    else:
        print("\n⚠️  The numbers differ from the MATLAB baseline.")
        print("   Possible causes:")
        print("   1. split_unequal does not replicate split_dataset.m exactly")
        print("   2. Difference in how the p-values are accumulated (FedCSL.m line 32)")
        print("   3. Check evaluate() against eva_DAG.m")

    bridge.quit()


if __name__ == "__main__":
    main()
