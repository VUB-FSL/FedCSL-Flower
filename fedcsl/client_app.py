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

The MATLAB engine is a per-process pool (``MatlabEnginePool``): with one
account/license it behaves as before (a single shared engine, all clients
serialized on it). With several accounts (``matlab-roots`` config, comma
separated installation paths), each client is assigned an engine by
round-robin (``client_idx % num_engines``), so clients on different engines
run their MATLAB calls in parallel instead of queueing on a single one.
"""

import os
import sys
import time

import numpy as np
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

# Project root = parent of the fedcsl/ package (where com_func/ lives for MATLAB).
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fedcsl.config import resolve_run_config
from fedcsl.datasets import load_partition
from fedcsl.matlab_bridge import MatlabBridge, MatlabEnginePool

from fedcsl.csl.hiton_pc import hiton_pc
from fedcsl.csl.calculate_weight import calculate_weight

# ── per-process MATLAB engine pool (1 engine per account/license) ────────────
_pool: MatlabEnginePool | None = None

# Per-process local-data cache (avoids regenerating data every round). The key
# includes every config field that determines the data.
_data_cache: dict = {}
_DATA_CONFIG_KEYS = (
    "dataset", "num-nodes", "num-samples", "data-seed", "graph-seed",
    "graph-degree", "sem-type", "nonlinear-type", "w-min", "w-max",
    "partition-scheme", "n-bins", "discretize-strategy", "per-client-w",
)


def _parse_matlab_roots(raw: str | None) -> list[str] | None:
    """'' / None -> None (1 engine, default install). 'a,b,c' -> ['a','b','c']."""
    raw = (raw or "").strip()
    if not raw:
        return None
    return [p.strip() for p in raw.split(",") if p.strip()]


def _get_pool(cfg: dict) -> MatlabEnginePool:
    """Build (once per process) the MATLAB engine pool from cfg['matlab-roots']."""
    global _pool
    if _pool is None:
        roots = _parse_matlab_roots(cfg.get("matlab-roots"))
        _pool = MatlabEnginePool(PROJECT_ROOT, roots)
    return _pool


def get_bridge(client_idx: int, cfg: dict) -> MatlabBridge:
    """Return the MATLAB engine assigned to this client (round-robin over the pool)."""
    pool = _get_pool(cfg)
    return pool.get(client_idx)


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
    bridge  = get_bridge(client_idx, cfg)
    print(f"  [Client {client_idx}] using MATLAB {bridge.label} (pid={bridge.pid})")

    if server_round == 1:
        # return _train_round1(msg, bridge, dataset, alpha, max_k, n_vars, client_idx)

        #New Call
        return _train_round1(msg, dataset, alpha, max_k, n_vars, client_idx)
    else:
        return _train_round2(msg, bridge, dataset, n_vars, client_idx)


# def _train_round1(
#     msg: Message,
#     bridge: MatlabBridge,
#     dataset: np.ndarray,
#     alpha: float,
#     max_k: int,
#     n_vars: int,
#     client_idx: int,
# ) -> Message:
#     """Step 1-1 + 1-2: HITON-PC for all variables + client weight w_k."""
#     engine_idx = getattr(bridge, "engine_idx", 0)
#     print(f"  [Client {client_idx}] R1 starting ({dataset.shape[0]} samples)... engine={bridge.label}")

#     t0 = time.time()
#     pvals_all = []
#     cn_mask   = np.zeros((n_vars, n_vars), dtype=np.float32)

#     for i in range(n_vars):
#         pc_i, pvals_i = bridge.hiton_pc(dataset, i, alpha, max_k)
#         for nb in pc_i:
#             cn_mask[i, nb] = 1.0
#         pvals_all.extend(pvals_i[i:].tolist())

#     w_k = bridge.calculate_weight(np.array(pvals_all), alpha)
#     t_round = time.time() - t0
#     print(f"  [Client {client_idx}] R1 done - weight={w_k:.4f} time={t_round:.2f}s (engine={bridge.label})")

#     arrays  = ArrayRecord([cn_mask.flatten()])
#     metrics = MetricRecord({
#         "weight": w_k,
#         "num-examples": float(dataset.shape[0]),
#         "client-idx": float(client_idx),
#         "engine-idx": float(engine_idx),
#         "time-round-s": float(t_round),
#     })
#     content = RecordDict({"arrays": arrays, "metrics": metrics})
#     return Message(content=content, reply_to=msg)



#
#-------------------------------------
# New _train_round1 method
#-------------------------------------
#

def _train_round1(
    msg: Message,
    dataset: np.ndarray,
    alpha: float,
    max_k: int,
    n_vars: int,
    client_idx: int,
) -> Message:
    """Step 1-1 + 1-2: HITON-PC for all variables + client weight w_k (pure Python)."""
    print(f"  [Client {client_idx}] R1 starting ({dataset.shape[0]} samples)... (Python)")

    # dataset is cached base-1 for MATLAB (round 2 still uses it); back to 0-based here
    data     = dataset.astype(int) - 1
    n_levels = data.max(axis=0) + 1          # = MATLAB's ns = max(data), per client

    t0 = time.time()
    pvals_all = []
    cn_mask   = np.zeros((n_vars, n_vars), dtype=np.float32)

    for i in range(n_vars):
        pc_i, pvals_i = hiton_pc(data, i, n_levels, alpha, max_k)
        for nb in pc_i:
            cn_mask[i, nb] = 1.0
        pvals_all.extend(np.asarray(pvals_i)[i:].tolist())   # each pair once, as FedCSL.m

    w_k = calculate_weight(np.array(pvals_all), alpha)
    t_round = time.time() - t0
    print(f"  [Client {client_idx}] R1 done - weight={w_k:.4f} time={t_round:.2f}s (Python)")

    arrays  = ArrayRecord([cn_mask.flatten()])
    metrics = MetricRecord({
        "weight": float(w_k),
        "num-examples": float(dataset.shape[0]),
        "client-idx": float(client_idx),
        "engine-idx": -1.0,                  # no MATLAB engine in round 1
        "time-round-s": float(t_round),
    })
    content = RecordDict({"arrays": arrays, "metrics": metrics})
    return Message(content=content, reply_to=msg)


def _train_round2(msg, bridge, dataset, n_vars, client_idx):
    """Step 3: receive skeleton S*, orient with local hill-climbing."""
    skeleton_flat = msg.content["arrays"].to_numpy_ndarrays()[0]
    skeleton      = skeleton_flat.reshape(n_vars, n_vars)
    engine_idx    = getattr(bridge, "engine_idx", 0)

    print(f"  [Client {client_idx}] R2 starting... engine={bridge.label}")

    t0 = time.time()
    A_k = bridge.hill_climb(dataset, skeleton)
    t_round = time.time() - t0

    print(f"  [Client {client_idx}] R2 done - {int(A_k.sum())} edges time={t_round:.2f}s (engine={bridge.label})")

    arrays  = ArrayRecord([A_k.astype(np.float32).flatten()])
    metrics = MetricRecord({
        "oriented-edges": float(A_k.sum()),
        "num-examples": float(dataset.shape[0]),
        "client-idx": float(client_idx),
        "engine-idx": float(engine_idx),
        "time-round-s": float(t_round),
    })
    content = RecordDict({"arrays": arrays, "metrics": metrics})
    return Message(content=content, reply_to=msg)
