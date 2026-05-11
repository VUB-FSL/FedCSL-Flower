"""
test_bridge.py
--------------
Verifica que MatlabBridge produce los mismos resultados que el código
MATLAB original. Correr desde la raíz del proyecto:

    conda activate fedcsl
    python python/test_bridge.py
"""

import os
import sys

import numpy as np

# agregar python/ al path para importar matlab_bridge
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from matlab_bridge import MatlabBridge

# ---- configuración -------------------------------------------------------
PROJECT_ROOT = r"C:\Users\kamil\Desktop_new\Stage\Proyectos\FedCSL-Flower"
MATLAB_SRC   = PROJECT_ROOT  # com_func/, dataset/, FedCSL.m están en la raíz
DATA_PATH    = os.path.join(PROJECT_ROOT, "dataset", "Child_5000samples.txt")
ALPHA  = 0.01
MAX_K  = 3
N_CLIENTS = 5
SEED   = 42
# --------------------------------------------------------------------------


def load_child_dataset():
    """Carga Child dataset igual que MATLAB: importdata(...)+1"""
    data = np.loadtxt(DATA_PATH, dtype=float)
    data = data + 1  # MATLAB: importdata(...)+1  (discreto base-1)
    return data


def split_unequal(data, m, seed=42):
    """
    Divide data en m partes con tamaños desiguales según Eq.(11) del paper.
    Mismo orden que split_dataset.m de MATLAB.
    """
    rng = np.random.default_rng(seed)
    idx = rng.permutation(data.shape[0])
    data = data[idx]

    n = data.shape[0]
    n_c1 = n // (2 * m)
    if m > 1:
        step = 2 * (n - m * n_c1) // (m * (m - 1))
    else:
        step = 0

    splits = []
    pos = 0
    for k in range(m):
        size_k = n_c1 + step * k
        splits.append(data[pos : pos + size_k])
        pos += size_k

    # el último cliente se lleva las muestras restantes
    if pos < n:
        splits[-1] = np.vstack([splits[-1], data[pos:]])

    return splits


def main():
    print("=" * 60)
    print("TEST MatlabBridge")
    print("=" * 60)

    # inicializar bridge
    bridge = MatlabBridge(MATLAB_SRC)

    # cargar datos
    print("\n[1] Cargando dataset Child...")
    data = load_child_dataset()
    print("MATLAB_SRC =", MATLAB_SRC)
    print("DATA_PATH  =", DATA_PATH)
    print(f"    Shape: {data.shape}, min={data.min():.0f}, max={data.max():.0f}")
    assert data.shape == (5000, 20), "Dataset Child debería ser 5000x20"
    assert data.min() >= 1, "Valores deberían ser >= 1 (base-1)"
    print("    ✅ Dataset cargado correctamente")

    # split
    datasets = split_unequal(data, N_CLIENTS, seed=SEED)
    sizes = [d.shape[0] for d in datasets]
    print(f"\n[2] Split en {N_CLIENTS} clientes: tamaños = {sizes}")
    assert sum(sizes) == 5000, "Las muestras deben sumar 5000"
    print("    ✅ Split correcto")

    # TEST 1: hiton_pc en cliente 0, variable 0
    print("\n[3] TEST hiton_pc (cliente 0, variable 0)...")
    pc, pvals = bridge.hiton_pc(datasets[0], target_idx=0, alpha=ALPHA, max_k=MAX_K)
    print(f"    Vecinos causales (0-based): {pc}")
    print(f"    Num p-values marginales:   {len(pvals)}")
    print(f"    P-values (primeros 5):     {pvals[:5].round(4)}")
    # verificaciones básicas de sanidad
    assert isinstance(pc, np.ndarray), "pc debe ser numpy array"
    assert isinstance(pvals, np.ndarray), "pvals debe ser numpy array"
    assert len(pvals) == 19, f"Para 20 variables, debe haber 19 p-values marginales para var 0, got {len(pvals)}"
    assert all(p >= 0 and p <= 1 for p in pvals if not np.isnan(p)), "p-values deben estar en [0,1]"
    print("    ✅ hiton_pc OK")

    # TEST 2: calculate_weight en cliente 0
    print("\n[4] TEST calculate_weight (cliente 0)...")
    # acumular p-values de todas las variables como hace FedCSL.m
    all_pvals = []
    for i in range(data.shape[1]):
        _, pvals_i = bridge.hiton_pc(datasets[0], target_idx=i, alpha=ALPHA, max_k=MAX_K)
        all_pvals.extend(pvals_i[i:].tolist())  # solo j > i, como línea 32 de FedCSL.m
    all_pvals = np.array(all_pvals)
    print(f"    Total p-values acumulados: {len(all_pvals)}")

    w = bridge.calculate_weight(all_pvals, alpha=ALPHA)
    print(f"    Peso cliente 0: {w:.4f}")
    assert 0 <= w <= 1, f"El peso debe estar en [0,1], got {w}"
    print("    ✅ calculate_weight OK")

    # TEST 3: hill_climb con skeleton sintético pequeño
    print("\n[5] TEST hill_climb (cliente 0, skeleton sintético)...")
    # Usar un skeleton simple para verificar que la función corre sin errores
    # En el pipeline real el skeleton viene del server después de Step 2
    n_vars = data.shape[1]
    # skeleton sintético: conectar vars 0-1, 1-2, 2-3 (cadena simple)
    skeleton_test = np.zeros((n_vars, n_vars))
    skeleton_test[0, 1] = skeleton_test[1, 0] = 1
    skeleton_test[1, 2] = skeleton_test[2, 1] = 1
    skeleton_test[2, 3] = skeleton_test[3, 2] = 1

    A = bridge.hill_climb(datasets[0], skeleton_test)
    print(f"    Shape de A: {A.shape}")
    print(f"    Suma de A (num edges orientados): {A.sum():.0f}")
    assert A.shape == (n_vars, n_vars), "A debe ser (n_vars, n_vars)"
    assert set(np.unique(A)).issubset({0.0, 1.0}), "A debe ser binaria (0s y 1s)"
    print("    ✅ hill_climb OK")

    # RESUMEN
    print("\n" + "=" * 60)
    print("✅ TODOS LOS TESTS PASARON")
    print("=" * 60)
    print("\nNúmeros de referencia para verificación manual:")
    print(f"  Vecinos de var 0 en cliente 0: {sorted(pc.tolist())}")
    print(f"  Peso de cliente 0:             {w:.4f}")
    print(f"  Edges orientados (skeleton test): {int(A.sum())}")

    bridge.quit()


if __name__ == "__main__":
    main()
