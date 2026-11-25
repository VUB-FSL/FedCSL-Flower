"""fedcsl/client_app.py — FedCSL ClientApp (pure Python, no MATLAB).

Round 1 (@app.train, round=1):
  - Run local HITON-PC for every variable
  - Compute client weight w_k
  - Return CN_mask (n_vars×n_vars) + w_k

Round 2 (@app.train, round=2):
  - Receive skeleton S* from the server
  - Run local hill climbing with BDeu, limited to the skeleton
  - Return A_k (local oriented DAG)

Data comes from ``fedcsl.datasets.load_partition`` (same source/partition as
FedDAG → honest comparison) as 0-based integer category codes.

The algorithm steps used to run in MATLAB (HITONPC_G2_plus, calculate_weight,
fedcsl_orient_local); they are now the Python functions in ``fedcsl.csl``,
checked against the MATLAB outputs (see tests/).
"""

import os
import sys
import time

from fedcsl_hd.client_app import train_fedcsl_hd
from dc_fncd.client_app import train_dc_fncd

import numpy as np
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict
from flwr.clientapp import ClientApp

# Project root = parent of the fedcsl/ package.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fedcsl.config import resolve_run_config
from fedcsl.csl.calculate_weight import calculate_weight
from fedcsl.csl.hill_climb import hill_climb
from fedcsl.csl.hiton_pc import hiton_pc
from fedcsl.datasets import load_partition

# Per-process local-data cache (avoids regenerating data every round). The key
# includes every config field that determines the data.
_data_cache: dict = {}
_DATA_CONFIG_KEYS = (
    "dataset", "num-nodes", "num-samples", "data-seed", "graph-seed",
    "graph-degree", "sem-type", "nonlinear-type", "w-min", "w-max",
    "partition-scheme", "n-bins", "discretize-strategy", "per-client-w",
    "data-dir",
)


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
    """Load (and cache) this client's local discrete data, 0-based int codes."""
    pid, npar = _client_id(context, int(cfg["num-clients"]))
    key = (pid, npar) + tuple(str(cfg.get(k)) for k in _DATA_CONFIG_KEYS)
    if key not in _data_cache:
        _data_cache[key] = np.asarray(load_partition(pid, npar, cfg), dtype=int)
    return _data_cache[key], pid, npar


# Client App
app = ClientApp()


@app.train()
def train(msg: Message, context: Context) -> Message:
    cfg = resolve_run_config(context.run_config)

    # FedCSL-HD: hand over before reading FedCSL's config keys (they are not sent)
    if str(cfg.get("algorithm", "fedcsl")) == "fedcsl-hd":
        dataset, client_idx, _ = _get_local_data(context, cfg)
        return train_fedcsl_hd(msg, context, dataset, client_idx)

    # DC-FNCD: hand over before FedCSL loads its data (DC-FNCD reads client_k.txt itself)
    if str(cfg.get("algorithm", "fedcsl")) == "dc-fncd":
        return train_dc_fncd(msg, context)

    # config from the server (FedCSL round protocol)
    config       = msg.content["config"]
    server_round = int(config["round"])
    alpha        = float(config["alpha"])
    max_k        = int(config["max_k"])
    n_vars       = int(config["n_vars"])

    dataset, client_idx, _ = _get_local_data(context, cfg)

    if server_round == 1:
        return _train_round1(msg, dataset, alpha, max_k, n_vars, client_idx)
    return _train_round2(msg, dataset, n_vars, client_idx)


def _train_round1(
    msg: Message,
    dataset: np.ndarray,
    alpha: float,
    max_k: int,
    n_vars: int,
    client_idx: int,
) -> Message:
    """Step 1-1 + 1-2: HITON-PC for all variables + client weight w_k."""
    print(f"  [Client {client_idx}] R1 starting ({dataset.shape[0]} samples)...")

    n_levels = dataset.max(axis=0) + 1          # = MATLAB's ns = max(data), per client

    t0 = time.time()
    pvals_all = []
    cn_mask   = np.zeros((n_vars, n_vars), dtype=np.float32)

    for i in range(n_vars):
        pc_i, pvals_i = hiton_pc(dataset, i, n_levels, alpha, max_k)
        for nb in pc_i:
            cn_mask[i, nb] = 1.0
        pvals_all.extend(np.asarray(pvals_i)[i:].tolist())   # each pair once, as FedCSL.m

    w_k = calculate_weight(np.array(pvals_all), alpha)
    t_round = time.time() - t0
    print(f"  [Client {client_idx}] R1 done - weight={w_k:.4f} time={t_round:.2f}s")

    arrays  = ArrayRecord([cn_mask.flatten()])
    metrics = MetricRecord({
        "weight": float(w_k),
        "num-examples": float(dataset.shape[0]),
        "client-idx": float(client_idx),
        "engine-idx": -1.0,                  # no MATLAB engine any more (kept for the timing report)
        "time-round-s": float(t_round),
    })
    content = RecordDict({"arrays": arrays, "metrics": metrics})
    return Message(content=content, reply_to=msg)


def _train_round2(msg, dataset, n_vars, client_idx):
    """Step 3: receive skeleton S*, orient with local hill climbing."""
    skeleton_flat = msg.content["arrays"].to_numpy_ndarrays()[0]
    skeleton      = skeleton_flat.reshape(n_vars, n_vars)

    print(f"  [Client {client_idx}] R2 starting...")

    t0 = time.time()
    A_k = hill_climb(dataset, skeleton)
    t_round = time.time() - t0

    print(f"  [Client {client_idx}] R2 done - {int(A_k.sum())} edges time={t_round:.2f}s")

    arrays  = ArrayRecord([A_k.astype(np.float32).flatten()])
    metrics = MetricRecord({
        "oriented-edges": float(A_k.sum()),
        "num-examples": float(dataset.shape[0]),
        "client-idx": float(client_idx),
        "engine-idx": -1.0,
        "time-round-s": float(t_round),
    })
    content = RecordDict({"arrays": arrays, "metrics": metrics})
    return Message(content=content, reply_to=msg)
