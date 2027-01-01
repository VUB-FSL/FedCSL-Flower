"""fedcsl/datasets/partition.py — discrete, unequal-split partitioning.

FedCSL needs **categorical** data (G^2 CI test + BDeu score), so this module:

  1. Reuses FedDAG's exact data generation (same Erdos-Renyi DAG / same seeds /
     same benchmark pool) so FedCSL and FedDAG consume *identical* per-client
     data — for ``simulation`` that means identical *before* discretisation.
  2. Splits the data with the unequal arithmetic-progression scheme from the
     FedCSL paper (Eq. 11 / Guo's ``split_dataset.m``). The same
     ``partition_sizes`` helper is mirrored in FedDAG so both frameworks slice
     the pool identically.
  3. Discretises continuous simulation output into integer category codes.

Output is 0-based integer codes, used directly by the Python client.
"""

import logging
import os

import numpy as np

from fedcsl.datasets.benchmarks import (
    BENCHMARKS,
    _load_benchmark_data,
    get_benchmark_dag,
)
from fedcsl.datasets.simulation import DAG, IIDSimulation

logger = logging.getLogger(__name__)


def partition_sizes(num_samples: int, num_partitions: int, scheme: str = "unequal") -> list[int]:
    """Per-client sample counts.

    ``total = num_samples * num_partitions`` is kept identical across schemes so
    that an equal-vs-unequal comparison uses the same amount of data overall.

    * ``"equal"``   -> ``[num_samples] * num_partitions`` (rounding remainder on
      the last client).
    * ``"unequal"`` -> arithmetic progression replicating MATLAB's
      ``split_dataset.m``: client 0 holds the least data, client m-1 the most.
      ``n1 = total // (2m)``, ``d = (2*(total - m*n1)) // (m*(m-1))``,
      ``size_k = n1 + d*k``. Keep the same boundaries until the last client,
      which receives any rows left by integer division. With one sample
      per client, only an equal split can keep all partitions nonempty.
    """
    m = int(num_partitions)
    total = int(num_samples) * m
    if m <= 1:
        return [total]
    if str(scheme).lower() == "equal":
        sizes = [int(num_samples)] * m
        sizes[-1] += total - sum(sizes)  # absorb rounding remainder
        return sizes
    if num_samples == 1:
        return [1] * m
    # Use the split_dataset.m progression for the first m - 1 clients.
    n1 = total // (2 * m)
    d = (2 * (total - m * n1)) // (m * (m - 1))
    sizes = [n1 + d * k for k in range(m)]
    sizes[-1] += total - sum(sizes)
    return sizes


def discretize(X: np.ndarray, n_bins: int = 4, strategy: str = "quantile") -> np.ndarray:
    """Per-variable ordinal discretisation of continuous data → codes 0..k-1.

    Each column is binned independently and the binning is fit on THIS array
    only (per-client) — realistic for a federated setting where a client cannot
    see other clients' data. Degenerate columns (constant / few unique values)
    collapse to fewer bins; FedCSL handles variable state counts via ``ns``.
    """
    from sklearn.preprocessing import KBinsDiscretizer

    X = np.asarray(X, dtype=float)
    n, d = X.shape
    out = np.zeros((n, d), dtype=np.int64)
    for j in range(d):
        col = X[:, j].reshape(-1, 1)
        n_unique = int(len(np.unique(col)))
        k = int(min(n_bins, max(1, n_unique)))
        if k <= 1:
            out[:, j] = 0
            continue
        try:
            try:
                est = KBinsDiscretizer(
                    n_bins=k, encode="ordinal", strategy=strategy, subsample=None
                )
            except TypeError:  # older sklearn without the `subsample` kwarg
                est = KBinsDiscretizer(n_bins=k, encode="ordinal", strategy=strategy)
            out[:, j] = est.fit_transform(col).astype(np.int64).ravel()
        except Exception:
            # Robust fallback: quantile edges + digitize
            edges = np.unique(np.quantile(col, np.linspace(0, 1, k + 1)))
            out[:, j] = np.clip(np.digitize(col.ravel(), edges[1:-1]), 0, k - 1)
    return out


def _load_from_data_dir(data_dir: str, partition_id: int, dataset: str, n_bins: int, disc_strategy: str) -> np.ndarray:
    """Load the same pre-generated client array FedDAG would consume (see
    bench/datasets/generate.py) and apply FedCSL's own post-processing on top
    — discretise for simulation data, round to int codes for benchmarks —
    instead of also regenerating the underlying continuous data from scratch.
    Guarantees both algorithms see byte-identical raw data before each one's
    own native representation (continuous vs discrete) is applied.
    """
    path = os.path.join(data_dir, f"client_{partition_id}.npy")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"data-dir='{data_dir}' set but '{path}' is missing. "
            f"Generate it first with bench/datasets/generate.py."
        )
    X = np.load(path).astype(np.float32)
    # 'custom' = own hand-made discrete graphs: already 0-based codes, keep them as they are
    if dataset == "custom" or is_benchmark_name_safe(dataset):
        return np.rint(X).astype(np.int64)
    return discretize(X, n_bins=n_bins, strategy=disc_strategy)


def is_benchmark_name_safe(dataset: str) -> bool:
    try:
        return dataset in BENCHMARKS
    except Exception:
        return False


def resolve_data_dimension(run_config: dict) -> int:
    """Resolve the variable count (n_vars), preferring explicitly supplied data.

    Matches FedDAG-Flower's dimension resolution so real-world deployments using
    ``DATA_DIR`` / ``data-dir``, ``TRUE_DAG_PATH``, or ``FEDERATED_DATA_PATH``
    never trigger bnlearn downloads just to discover ``n_vars``.
    """
    true_dag_path = os.environ.get("TRUE_DAG_PATH") or run_config.get("true-dag-path")
    if true_dag_path and os.path.exists(str(true_dag_path)):
        p = str(true_dag_path)
        if p.endswith(".csv"):
            import pandas as pd
            return int(pd.read_csv(p).shape[0])
        return int(np.load(p, allow_pickle=False, mmap_mode="r").shape[0])

    data_dir = os.environ.get("DATA_DIR") or run_config.get("data-dir")
    if data_dir:
        path = os.path.join(str(data_dir), "client_0.npy")
        if os.path.exists(path):
            rows = np.load(path, allow_pickle=False, mmap_mode="r")
            if rows.ndim != 2 or rows.shape[0] < 1 or rows.shape[1] < 1:
                raise ValueError(f"External client data must be a nonempty 2D matrix: {path}")
            return int(rows.shape[1])

    local_env_path = os.environ.get("FEDERATED_DATA_PATH")
    if local_env_path and os.path.exists(local_env_path):
        if local_env_path.endswith(".csv"):
            import pandas as pd
            return int(pd.read_csv(local_env_path, nrows=1).shape[1])
        return int(np.load(local_env_path, allow_pickle=False, mmap_mode="r").shape[1])

    dataset = str(run_config.get("dataset", "simulation")).lower()
    if dataset != "custom" and is_benchmark_name_safe(dataset):
        return len(BENCHMARKS[dataset]["nodes"])
    return int(run_config["num-nodes"])


def load_partition(
    partition_id: int,
    num_partitions: int,
    run_config: dict,
) -> np.ndarray:
    """Return this client's LOCAL DISCRETE data as 0-based integer codes.

    Benchmark path: same pool + same ``np.random.default_rng(data_seed)`` draw as
    FedDAG's ``load_benchmark_partition``; only the per-client slice offsets
    follow ``partition_sizes`` (unequal-aware).

    Simulation path: faithful copy of FedDAG's ``load_partition`` simulation
    branch (same DAG, ``W_all[0]`` in IID mode, ``noise_scale=1.0``,
    ``seed = data_seed + partition_id``), with ``n = sizes[partition_id]`` and a
    final discretisation step.
    """
    dataset = str(run_config.get("dataset", "child")).lower()
    
    # Added support for loading local client data
    local_env_path = os.environ.get("FEDERATED_DATA_PATH")
    if local_env_path:
        if not os.path.exists(local_env_path):
            raise FileNotFoundError(f"FEDERATED_DATA_PATH '{local_env_path}' not found.")
        if local_env_path.endswith('.csv'):
            import pandas as pd
            X = pd.read_csv(local_env_path).values.astype(np.float32)
        else:
            X = np.load(local_env_path).astype(np.float32)
            
        if is_benchmark_name_safe(dataset):
            return np.rint(X).astype(np.int64)
            
        n_bins = int(run_config.get("n-bins", 4))
        disc_strategy = str(run_config.get("discretize-strategy", "quantile"))
        return discretize(X, n_bins=n_bins, strategy=disc_strategy)

    data_dir = os.environ.get("DATA_DIR") or run_config.get("data-dir")
    if data_dir:
        n_bins = int(run_config.get("n-bins", 2))
        disc_strategy = str(run_config.get("discretize-strategy", "quantile"))
        return _load_from_data_dir(str(data_dir), partition_id, dataset, n_bins, disc_strategy)
    num_samples = int(run_config.get("num-samples", 6000))
    data_seed = int(run_config.get("data-seed", 2022))
    scheme = str(run_config.get("partition-scheme", "unequal"))

    sizes = partition_sizes(num_samples, num_partitions, scheme)
    offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
    start = int(offsets[partition_id])
    size_k = int(sizes[partition_id])

    # ── Benchmark (already categorical) ──────────────────────────────────────
    if dataset in BENCHMARKS:
        _ = get_benchmark_dag(dataset)  # ensure DAG + node names are cached
        n_total = num_samples * num_partitions
        X_real = _load_benchmark_data(dataset, n_total=n_total)
        N_real = len(X_real)
        total_needed = n_total
        rng = np.random.default_rng(data_seed)
        replace = total_needed > N_real
        if replace:
            logger.warning(
                "Benchmark '%s': requested %d total samples but cached pool has only %d rows — "
                "sampling with replacement (duplicates across/within clients may inflate G^2 tests).",
                dataset, total_needed, N_real,
            )
        indices = rng.choice(N_real, size=total_needed, replace=replace)
        X_local = X_real[indices[start : start + size_k]]
        return np.rint(X_local).astype(np.int64)

    # ── Simulation (continuous SEM → discretise) ─────────────────────────────
    d            = int(run_config["num-nodes"])
    graph_seed   = int(run_config.get("graph-seed",   42))
    graph_degree = float(run_config.get("graph-degree", 1.0))
    w_min        = float(run_config.get("w-min",       0.5))
    w_max        = float(run_config.get("w-max",       2.0))
    noise_scale  = float(run_config.get("noise-scale", 1.0))
    n_bins       = int(run_config.get("n-bins",        2))
    disc_strategy = str(run_config.get("discretize-strategy", "quantile"))

    raw_sem = str(run_config.get("sem-type", "linear")).lower()
    if raw_sem == "linear":
        method = "linear"
        nl_type = str(run_config.get("nonlinear-type", "mlp")).lower()
    elif raw_sem == "nonlinear":
        method = "nonlinear"
        nl_type = str(run_config.get("nonlinear-type", "mlp")).lower()
    elif raw_sem in ("mlp", "gp", "mim", "gp-add", "quadratic"):
        method = "nonlinear"
        nl_type = raw_sem
    else:
        raise ValueError(
            f"Unknown sem-type '{raw_sem}'. Expected 'linear', 'nonlinear', "
            f"or one of 'mlp', 'gp', 'mim', 'gp-add', 'quadratic'."
        )

    n_edges = int(graph_degree * d)
    B_true, W_all = DAG.er_graph(
        n_nodes=d,
        n_edges=n_edges,
        weight_range=(w_min, w_max),
        seed=graph_seed,
        num_client=num_partitions,
    )

    # IID: all clients share the same weighted DAG (W_all[0]); only the noise
    # realisation differs (via data_seed + partition_id). per-client-w=1 gives
    # each client its own W (legacy / non-IID-by-W), matching FedDAG.
    per_client_w = str(run_config.get("per-client-w", 0)) not in ("0", "False", "false", "")
    W_index = partition_id if per_client_w else 0
    W_local = W_all[W_index].astype(np.float32)

    sim = IIDSimulation(
        W=W_local,
        n=size_k,
        method=method,
        sem_type=nl_type if method == "nonlinear" else "gauss",
        noise_scale=noise_scale,
        seed=data_seed + partition_id,
    )
    X_cont = sim.X.astype(np.float32)
    return discretize(X_cont, n_bins=n_bins, strategy=disc_strategy)
