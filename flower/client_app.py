"""flower/client_app.py — FedCSL
ClientApp con lógica de cliente FedCSL.

Ronda 1 (@app.train, round=1):
  - Corre HITON-PC local para todas las variables
  - Calcula peso w_k
  - Devuelve CN_mask (n_vars×n_vars) + w_k

Ronda 2 (@app.train, round=2):
  - Recibe skeleton S* del server
  - Corre hill-climbing local con BDeu
  - Devuelve A_k (DAG local orientado)

El MATLAB engine se instancia como singleton por proceso — todos los
clientes simulados en el mismo proceso comparten una sola instancia.
"""

import os
import sys

import numpy as np
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

# RUTAS
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from flower.task import get_dataset_for_client
from matlab_bridge import MatlabBridge

### MATLAB SINGLETON MATLAB ENGINE
# ── singleton del MATLAB engine ───────────────────────────────────────────────
_bridge: MatlabBridge | None = None

def get_bridge() -> MatlabBridge:
    """Retorna la instancia compartida del MATLAB engine."""
    global _bridge
    if _bridge is None:
        _bridge = MatlabBridge(PROJECT_ROOT)
    return _bridge

# Client App
app = ClientApp()

@app.train()
def train(msg: Message, context: Context) -> Message:
    # leer config — viene como ConfigRecord bajo el key "config"
    config       = msg.content["config"]
    server_round = int(config["round"])
    alpha        = float(config["alpha"])
    max_k        = int(config["max_k"])
    n_vars       = int(config["n_vars"])

    # identificar cliente
    n_clients  = int(context.run_config.get("n-clients", 5))
    client_idx = int(context.node_id) % n_clients

    dataset = get_dataset_for_client(client_idx, n_clients)
    bridge  = get_bridge()

    if server_round == 1:
        return _train_round1(msg, bridge, dataset, alpha, max_k, n_vars, client_idx)
    else:
        return _train_round2(msg, bridge, dataset, n_vars, client_idx)


def _train_round1(
    msg: Message,
    bridge: MatlabBridge,
    dataset: np.ndarray,
    alpha: float,
    max_k: int,
    n_vars: int,
    client_idx: int,
) -> Message:
    """
    Step 1-1 + 1-2: HITON-PC para todas las variables + calcular peso w_k.
    Devuelve CN_mask aplanada + w_k como métrica.
    """
    print(f"  [Cliente {client_idx}] R1 — HITON-PC ({dataset.shape[0]} muestras)...")

    pvals_all = []
    cn_mask   = np.zeros((n_vars, n_vars), dtype=np.float32)

    for i in range(n_vars):
        pc_i, pvals_i = bridge.hiton_pc(dataset, i, alpha, max_k)
        for nb in pc_i:
            cn_mask[i, nb] = 1.0
        pvals_all.extend(pvals_i[i:].tolist())

    w_k = bridge.calculate_weight(np.array(pvals_all), alpha)
    print(f"  [Cliente {client_idx}] peso={w_k:.4f}, vecinos={int(cn_mask.sum())}")

    arrays  = ArrayRecord([cn_mask.flatten()])
    metrics = MetricRecord({"weight": w_k, "num-examples": float(dataset.shape[0])})
    content = RecordDict({"arrays": arrays, "metrics": metrics})
    return Message(content=content, reply_to=msg)


def _train_round2( msg,bridge, dataset, n_vars, client_idx):
    """
    Step 3: recibe skeleton S*, orienta con hill-climbing local.
    Devuelve A_k aplanada.
    """
    # extraer skeleton del mensaje del server
    skeleton_flat = msg.content["arrays"].to_numpy_ndarrays()[0]
    skeleton      = skeleton_flat.reshape(n_vars, n_vars)

    print(f"  [Cliente {client_idx}] R2 — hill-climbing local...")
    A_k = bridge.hill_climb(dataset, skeleton)
    print(f"  [Cliente {client_idx}] {int(A_k.sum())} edges orientados")

    arrays  = ArrayRecord([A_k.astype(np.float32).flatten()])
    metrics = MetricRecord({"oriented-edges": float(A_k.sum()), "num-examples": float(dataset.shape[0])})
    content = RecordDict({"arrays": arrays, "metrics": metrics})
    return Message(content=content, reply_to=msg)
