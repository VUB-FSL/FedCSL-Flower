"""quickstart-numpy: A Flower / NumPy app."""

### RUTAS
import os

import numpy as np

PROJECT_ROOT = r"C:\Users\kamil\Desktop_new\Stage\Proyectos\FedCSL-Flower"
DATA_PATH    = os.path.join(PROJECT_ROOT, "dataset", "Child_5000samples.txt")
GRAPH_PATH   = os.path.join(PROJECT_ROOT, "dataset", "Child_graph.txt")

# DATOS
def load_data():
    """Carga dataset y ground truth. Valores base-1 como MATLAB."""
    data         = np.loadtxt(DATA_PATH,  dtype=float) + 1
    ground_truth = np.loadtxt(GRAPH_PATH, dtype=float)
    return data, ground_truth


def split_unequal(data: np.ndarray, m: int) -> list[np.ndarray]:
    """
    Replica split_dataset.m — corte secuencial sin shuffle (Eq. 11 del paper).
    Tamaños en progresión aritmética: cliente 0 tiene menos muestras que cliente m-1.
    """
    n    = data.shape[0]
    n_c1 = n // (2 * m)
    d    = (2 * (n - m * n_c1)) // (m * (m - 1)) if m > 1 else 0
    splits, pos = [], 0
    for k in range(m):
        size_k = n_c1 + d * k
        splits.append(data[pos: pos + size_k])
        pos += size_k
    return splits


def get_dataset_for_client(client_idx: int, n_clients: int) -> np.ndarray:
    """Retorna el slice de datos correspondiente al cliente `client_idx`."""
    data, _ = load_data()
    splits  = split_unequal(data, n_clients)
    return splits[client_idx]


## Agregacion server-side
#  Es igual a fedcsl_centralized.py 

def aggregate_neighbors(
    PCs: list[list[set]],
    W: np.ndarray,
    n_vars: int,
) -> list[np.ndarray]:
    """
    Steps 1-3 y 1-4: vecinos causales óptimos por variable.

    PCs[k][i] = set de vecinos de variable i en cliente k
    W          = array (m,) de pesos
    """
    causal_adjs = []
    for var in range(n_vars):
        # Step 1-3: número óptimo de vecinos (weighted vote)
        vec2num = np.zeros(n_vars)
        for k, pc_k in enumerate(PCs):
            vec2num[len(pc_k[var])] += W[k]
        num_adj = int(np.argmax(vec2num))

        # Step 1-4: qué variables son vecinos (weighted vote)
        vec2var = np.zeros(n_vars)
        for k, pc_k in enumerate(PCs):
            for v in pc_k[var]:
                vec2var[v] += W[k]
        top = np.argsort(-vec2var)[:num_adj]
        causal_adjs.append(top)
    return causal_adjs

def build_tgs(causal_adjs: list[np.ndarray], n_vars: int) -> np.ndarray:
    """Construye el Tentative Global Skeleton."""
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
    """Step 2 — Eq. (7) y (8): corrige edges asimétricos en TGS."""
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
    """Step 3 server-side — Eq. (9) y (10): combina DAGs locales."""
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


## EVALUACION
def evaluate_dag(dag: np.ndarray, ground_truth: np.ndarray) -> dict:
    """SHD, F1, precision, recall."""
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
