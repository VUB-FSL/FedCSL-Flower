"""fedcsl/task.py — server-side aggregation helpers for FedCSL.

These functions implement the *Python* (server-side) half of FedCSL, identical
to ``fedcsl_centralized.py`` and to the relevant steps of ``FedCSL.m``:

  * Steps 1-3 / 1-4 : weighted neighbour aggregation        -> aggregate_neighbors
  * build TGS                                                -> build_tgs
  * Step 2 (Eq. 7/8): asymmetric-edge correction            -> correct_asymmetric_edges
  * Step 3 (Eq. 9/10): orientation aggregation              -> aggregate_orientations
  * legacy metric (kept for reference, NOT the comparison)  -> evaluate_dag

Data loading / partitioning now lives in ``fedcsl.datasets`` and evaluation for
the FedCSL-vs-FedDAG comparison uses ``fedcsl.evaluation.MetricsDAG``.
"""

import numpy as np


def aggregate_neighbors(
    PCs: list[list[set]],
    W: np.ndarray,
    n_vars: int,
) -> list[np.ndarray]:
    """Steps 1-3 and 1-4: optimal causal neighbours per variable (weighted vote).

    PCs[k][i] = set of neighbours of variable i on client k
    W         = array (m,) of client weights
    """
    causal_adjs = []
    for var in range(n_vars):
        # Step 1-3: optimal number of neighbours (weighted vote)
        vec2num = np.zeros(n_vars)
        for k, pc_k in enumerate(PCs):
            vec2num[len(pc_k[var])] += W[k]
        num_adj = int(np.argmax(vec2num))

        # Step 1-4: which variables are neighbours (weighted vote)
        vec2var = np.zeros(n_vars)
        for k, pc_k in enumerate(PCs):
            for v in pc_k[var]:
                vec2var[v] += W[k]
        top = np.argsort(-vec2var)[:num_adj]
        causal_adjs.append(top)
    return causal_adjs


def build_tgs(causal_adjs: list[np.ndarray], n_vars: int) -> np.ndarray:
    """Build the Tentative Global Skeleton."""
    TGS = np.zeros((n_vars, n_vars))
    for var, neighbors in enumerate(causal_adjs):
        for nb in neighbors:
            TGS[var, nb] = 1
    return TGS


def correct_asymmetric_edges(
    TGS: np.ndarray,
    W: np.ndarray,
    PCs: list[list[set]],
    n_vars: int,
    m: int,
) -> np.ndarray:
    """Step 2 — Eq. (7) and (8): correct asymmetric edges in the TGS."""
    skeleton = TGS.copy()
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if TGS[i, j] == TGS[j, i]:
                continue
            score = sum(
                W[k] * (2 if (j in PCs[k][i] and i in PCs[k][j])
                         else -2 if (j not in PCs[k][i] and i not in PCs[k][j])
                         else 0)
                for k in range(m)
            )
            skeleton[i, j] = skeleton[j, i] = 1 if score >= 0 else 0
    return skeleton


def aggregate_orientations(
    As: list[np.ndarray],
    W: np.ndarray,
) -> np.ndarray:
    """Step 3 server-side — Eq. (9) and (10): combine local oriented DAGs.

    Convention: ``dag[i, j] = 1`` means edge i -> j (row = parent, col = child),
    the same convention as FedDAG's ``B_true`` so metrics port directly.
    """
    As_avg = sum(A * w for A, w in zip(As, W))
    n_vars = As_avg.shape[0]
    dag    = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if As_avg[i, j] == 0 and As_avg[j, i] == 0:
                continue
            if As_avg[i, j] >= As_avg[j, i]:
                dag[i, j] = 1
            else:
                dag[j, i] = 1
    return dag


def evaluate_dag(dag: np.ndarray, ground_truth: np.ndarray) -> dict:
    """LEGACY FedCSL metric (skeleton-based SHD/F1). Kept for reference only.

    The honest FedCSL-vs-FedDAG comparison uses ``fedcsl.evaluation.MetricsDAG``
    instead (same code as FedDAG). This reproduces the original FedCSL numbers
    (e.g. the MATLAB baseline SHD=3, F1=0.9167 on Child).
    """
    n  = dag.shape[0]
    tp = fp = fn = shd = 0
    for i in range(n):
        for j in range(i + 1, n):
            pred_edge = dag[i, j] or dag[j, i]
            true_edge = ground_truth[i, j] or ground_truth[j, i]
            if true_edge and pred_edge:
                tp += 1
                if dag[i, j] != ground_truth[i, j] or dag[j, i] != ground_truth[j, i]:
                    shd += 1
            elif true_edge:
                fn += 1; shd += 1
            elif pred_edge:
                fp += 1; shd += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall    = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    return {"SHD": shd, "F1": f1, "precision": precision, "recall": recall}
