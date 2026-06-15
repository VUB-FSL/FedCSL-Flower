"""fedcsl/client_app.py — FedCSL ClientApp.

Round 1 (@app.train, round=1):
  - Run local HITON-PC for every variable
  - Compute client weight w_k
  - Return CN_mask (n_vars×n_vars) + w_k

Round 2 (@app.train, round=2):
  - Receive skeleton S* from the server
  - Run local hill-climbing with BDeu
  - Return A_k (local oriented DAG)

Data now comes from ``fedcsl.datasets.load_partition`` (same source/partition as
FedDAG → honest comparison). The local data are 0-based integer category codes;
the +1 base-1 shift expected by the MATLAB engine is applied here.

The MATLAB engine is a per-process singleton — all simulated clients in the same
process share one instance.
"""

import os
import sys

import numpy as np
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

# Project root = parent of the fedcsl/ package (where com_func/ lives for MATLAB).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fedcsl.config import resolve_run_config
from fedcsl.datasets import load_partition
from fedcsl.matlab_bridge import MatlabBridge

# ── singleton MATLAB engine ───────────────────────────────────────────────────
_bridge: MatlabBridge | None = None

# Per-process local-data cache (avoids regenerating data every round). The key
# includes every config field that determines the data.
_data_cache: dict = {}
_DATA_CONFIG_KEYS = (
    "dataset", "num-nodes", "num-samples", "data-seed", "graph-seed",
    "graph-degree", "sem-type", "nonlinear-type", "w-min", "w-max",
    "partition-scheme", "n-bins", "discretize-strategy", "per-client-w",
)


def get_bridge() -> MatlabBridge:
    """Return the shared MATLAB engine instance."""
    global _bridge
    if _bridge is None:
        _bridge = MatlabBridge(PROJECT_ROOT)
    return _bridge


def _client_id(context: Context, num_clients_cfg: int) -> tuple[int, int]:
    """Stable (partition_id, num_partitions).

    Prefer Flower's node_config (set via --federation-config num_supernodes=N);
    fall back to node_id % num_clients when running without it.
    """
    try:
        pid = int(context.node_config["partition-id"])
        npar = int(context.node_config["num-partitions"])
        return pid, npar
    except (KeyError, TypeError, AttributeError):
        npar = int(num_clients_cfg)
        return int(context.node_id) % npar, npar


def _get_local_data(context: Context, cfg: dict) -> tuple[np.ndarray, int, int]:
    """Load (and cache) this client's local discrete data, base-1 for MATLAB."""
    pid, npar = _client_id(context, int(cfg["num-clients"]))
    key = (pid, npar) + tuple(str(cfg.get(k)) for k in _DATA_CONFIG_KEYS)
    if key not in _data_cache:
        X = load_partition(pid, npar, cfg)          # 0-based int codes
        _data_cache[key] = X.astype(float) + 1.0    # base-1 like MATLAB
    return _data_cache[key], pid, npar


# Client App
app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    # config from the server (FedCSL round protocol)
    config       = msg.content["config"]
    server_round = int(config["round"])
    alpha        = float(config["alpha"])
    max_k        = int(config["max_k"])
    n_vars       = int(config["n_vars"])

    cfg = resolve_run_config(context.run_config)
    dataset, client_idx, _ = _get_local_data(context, cfg)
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
    """Step 1-1 + 1-2: HITON-PC for all variables + client weight w_k."""
    print(f"  [Client {client_idx}] R1 starting ({dataset.shape[0]} samples)...")

    pvals_all = []
    cn_mask   = np.zeros((n_vars, n_vars), dtype=np.float32)

    for i in range(n_vars):
        pc_i, pvals_i = bridge.hiton_pc(dataset, i, alpha, max_k)
        for nb in pc_i:
            cn_mask[i, nb] = 1.0
        pvals_all.extend(pvals_i[i:].tolist())

    w_k = bridge.calculate_weight(np.array(pvals_all), alpha)
    print(f"  [Client {client_idx}] R1 done - weight={w_k:.4f}")

    arrays  = ArrayRecord([cn_mask.flatten()])
    metrics = MetricRecord({"weight": w_k, "num-examples": float(dataset.shape[0])})
    content = RecordDict({"arrays": arrays, "metrics": metrics})
    return Message(content=content, reply_to=msg)


def _train_round2(msg, bridge, dataset, n_vars, client_idx):
    """Step 3: receive skeleton S*, orient with local hill-climbing."""
    skeleton_flat = msg.content["arrays"].to_numpy_ndarrays()[0]
    skeleton      = skeleton_flat.reshape(n_vars, n_vars)

    print(f"  [Client {client_idx}] R2 starting...")

    A_k = bridge.hill_climb(dataset, skeleton)

    print(f"  [Client {client_idx}] R2 done - {int(A_k.sum())} edges")

    arrays  = ArrayRecord([A_k.astype(np.float32).flatten()])
    metrics = MetricRecord({"oriented-edges": float(A_k.sum()), "num-examples": float(dataset.shape[0])})
    content = RecordDict({"arrays": arrays, "metrics": metrics})
    return Message(content=content, reply_to=msg)
