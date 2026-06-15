"""
fedcsl_centralized.py
---------------------
Equivalente Python de FedCSL.m — todo en un proceso, sin Flower.
Sirve para verificar que la lógica de agregación en Python produce
los mismos resultados que el MATLAB original antes de federar.

Correr desde la raíz del proyecto:
    conda activate fedcsl
    python fedcsl_centralized.py
"""

import time

import numpy as np

from fedcsl.matlab_bridge import MatlabBridge

# ── configuración ────────────────────────────────────────────────────────────
PROJECT_ROOT = r"C:\Users\kamil\Desktop_new\Stage\Proyectos\FedCSL-Flower"
DATA_PATH    = PROJECT_ROOT + r"\dataset\Child_5000samples.txt"
GRAPH_PATH   = PROJECT_ROOT + r"\dataset\Child_graph.txt"
ALPHA        = 0.01
MAX_K        = 3
N_CLIENTS    = 5
SEED         = 42
# ─────────────────────────────────────────────────────────────────────────────


# ══════════════════════════════════════════════════════════════════════════════
# Utilidades de datos
# ══════════════════════════════════════════════════════════════════════════════

def load_data():
    data         = np.loadtxt(DATA_PATH,  dtype=float) + 1  # base-1 como MATLAB
    ground_truth = np.loadtxt(GRAPH_PATH, dtype=float)
    return data, ground_truth


def split_unequal(data, m, seed=42):
    """Eq. (11) del paper — misma lógica que split_dataset.m"""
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
    if pos < n:                          # muestras restantes al último cliente
        splits[-1] = np.vstack([splits[-1], data[pos:]])
    return splits


# ══════════════════════════════════════════════════════════════════════════════
# Lógica de agregación SERVER-SIDE (Python puro, sin MATLAB)
# Equivalente a las líneas 40-71 de FedCSL.m
# ══════════════════════════════════════════════════════════════════════════════

def aggregate_neighbors(PCs, W, n_vars):
    """
    Steps 1-3 y 1-4: determina el conjunto óptimo de vecinos causales
    para cada variable mediante agregación ponderada entre clientes.

    PCs   : lista de listas — PCs[k][i] = array de vecinos de var i en cliente k
    W     : array (m,) de pesos de clientes
    n_vars: número de variables

    Retorna
    -------
    causal_adjs : lista de n_vars arrays, cada uno con los índices de vecinos
    """
    causal_adjs = []
    for var in range(n_vars):
        # Step 1-3: número óptimo de vecinos (weighted vote)
        vec2num = np.zeros(n_vars)          # índice = número de vecinos
        for k, pc_k in enumerate(PCs):
            n_neighbors = len(pc_k[var])
            vec2num[n_neighbors] += W[k]
        num_adj = int(np.argmax(vec2num))   # número con mayor peso acumulado

        # Step 1-4: cuáles variables son vecinos (weighted vote)
        vec2var = np.zeros(n_vars)
        for k, pc_k in enumerate(PCs):
            for v in pc_k[var]:
                vec2var[v] += W[k]
        top = np.argsort(-vec2var)[:num_adj]
        causal_adjs.append(top)

    return causal_adjs


def build_tgs(causal_adjs, n_vars):
    """Construye el Tentative Global Skeleton a partir de causal_adjs."""
    TGS = np.zeros((n_vars, n_vars))
    for var, neighbors in enumerate(causal_adjs):
        for nb in neighbors:
            TGS[var, nb] = 1
    return TGS


def correct_asymmetric_edges(TGS, W, PCs, n_vars, m):
    """
    Step 2 — Eq. (7) y (8): corrige edges asimétricos en TGS.
    Equivalente a TGS2skeleton.m
    """
    skeleton = TGS.copy()

    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if TGS[i, j] == TGS[j, i]:
                continue                   # simétrico — nada que corregir

            # edge asimétrico: calcular score entre todos los clientes
            score = 0.0
            for k in range(m):
                i_in_j = j in PCs[k][i]   # j es vecino de i en cliente k
                j_in_i = i in PCs[k][j]   # i es vecino de j en cliente k

                if i_in_j and j_in_i:
                    score += W[k] * 2
                elif not i_in_j and not j_in_i:
                    score += W[k] * (-2)
                # caso mixto: contribución 0

            if score >= 0:
                skeleton[i, j] = skeleton[j, i] = 1
            else:
                skeleton[i, j] = skeleton[j, i] = 0

    return skeleton


def aggregate_orientations(As, W):
    """
    Step 3 server-side — Eq. (9) y (10):
    combina las matrices de adyacencia orientadas de cada cliente.
    """
    As_avg = sum(A * w for A, w in zip(As, W))

    n_vars = As_avg.shape[0]
    dag = np.zeros((n_vars, n_vars))

    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            if As_avg[i, j] == 0 and As_avg[j, i] == 0:
                continue                   # sin edge
            if As_avg[i, j] >= As_avg[j, i]:
                dag[i, j] = 1             # i → j
            else:
                dag[j, i] = 1             # j → i

    return dag


# ══════════════════════════════════════════════════════════════════════════════
# Evaluación
# ══════════════════════════════════════════════════════════════════════════════

def evaluate(dag, ground_truth):
    """
    Calcula SHD, F1, precision y recall comparando dag con ground_truth.
    Ambas matrices son (n_vars x n_vars) con valores 0/1.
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
                # dirección equivocada = reverse (+1 SHD)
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
# Pipeline principal — equivalente directo de FedCSL.m
# ══════════════════════════════════════════════════════════════════════════════

def fedcsl_centralized(datasets, bridge, alpha=0.01, max_k=3):
    """
    Corre FedCSL completo en un solo proceso.
    Estructura idéntica a FedCSL.m para facilitar verificación.
    """
    m      = len(datasets)
    n_vars = datasets[0].shape[1]

    t0 = time.time()

    # ── Step 1-1 + 1-2: cada cliente corre HITON-PC y calcula su peso ────────
    print(f"\n[Step 1] Federated Causal Neighbor Learning ({m} clientes)...")
    PCs = []   # PCs[k][i] = vecinos causales de var i en cliente k
    W   = np.zeros(m)

    for k, dataset in enumerate(datasets):
        pvals_all = []
        pc_k = []
        
        for i in range(n_vars):
            pc_i, pvals_i = bridge.hiton_pc(dataset, i, alpha, max_k)
            pc_k.append(set(pc_i.tolist()))
            # acumular solo j > i, igual que FedCSL.m línea 32
            pvals_all.extend(pvals_i[i:].tolist())

        PCs.append(pc_k)
        W[k] = bridge.calculate_weight(np.array(pvals_all), alpha)
        print(f"  Cliente {k}: {dataset.shape[0]} muestras, peso={W[k]:.4f}")

    print(f"  Pesos: {np.round(W, 4)}")

    # ── Steps 1-3, 1-4, Step 2: aggregación en el server (Python puro) ───────
    print("\n[Step 2] Federated Global Skeleton Construction...")
    causal_adjs = aggregate_neighbors(PCs, W, n_vars)
    TGS         = build_tgs(causal_adjs, n_vars)
    skeleton    = correct_asymmetric_edges(TGS, W, PCs, n_vars, m)
    n_edges     = int(skeleton.sum() / 2)
    print(f"  Skeleton: {n_edges} edges")

    # ── Step 3: cada cliente orienta con hill-climbing, server agrega ─────────
    print("\n[Step 3] Federated Skeleton Orientation...")
    As = []
    for k, dataset in enumerate(datasets):
        A_k = bridge.hill_climb(dataset, skeleton)
        As.append(A_k)
        print(f"  Cliente {k}: {int(A_k.sum())} edges orientados")

    dag = aggregate_orientations(As, W)

    elapsed = time.time() - t0
    return dag, elapsed


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
# nuvo split para replicar exactamente split_dataset.m de MATLAB
def split_unequal(data, m):
    """
    Replica split_dataset.m exactamente.
    Sin shuffle — corta secuencialmente en bloques de tamaño aritmetico.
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
    print("FedCSL Centralizado — verificación contra baseline MATLAB")
    print("=" * 60)

    # cargar datos
    data, ground_truth = load_data()
    datasets = split_unequal(data, N_CLIENTS) # nueva funcion split_unequal que replica exactamente split_dataset.m
    print(f"\nDataset: Child {data.shape}, clientes: {N_CLIENTS}, seed: {SEED}")

    # inicializar bridge
    bridge = MatlabBridge(PROJECT_ROOT)

    # correr pipeline
    dag, elapsed = fedcsl_centralized(datasets, bridge, ALPHA, MAX_K)

    # evaluar
    metrics = evaluate(dag, ground_truth)

    print("\n" + "=" * 60)
    print("RESULTADOS")
    print("=" * 60)
    print(f"  SHD       = {metrics['SHD']}")
    print(f"  F1        = {metrics['F1']:.4f}")
    print(f"  Precision = {metrics['precision']:.4f}")
    print(f"  Recall    = {metrics['recall']:.4f}")
    print(f"  Tiempo    = {elapsed:.4f} s")

    print("\n" + "=" * 60)
    print("BASELINE MATLAB (referencia):")
    print("  SHD=3, F1=0.9167, Precision=0.9565, Recall=0.8800")
    print("=" * 60)

    # verificación automática
    if metrics['SHD'] == 3 and abs(metrics['F1'] - 0.9167) < 0.001:
        print("\n✅ REPLICACIÓN EXITOSA — números coinciden con MATLAB")
    else:
        print("\n⚠️  Los números difieren del baseline MATLAB.")
        print("   Causas posibles:")
        print("   1. La función split_unequal no replica split_dataset.m exactamente")
        print("   2. Diferencia en cómo se acumulan los p-values (línea 32 FedCSL.m)")
        print("   3. Revisar evaluate() vs eva_DAG.m")

    bridge.quit()


if __name__ == "__main__":
    main()
