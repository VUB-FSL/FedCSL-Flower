# fedcsl/datasets/__init__.py

import os

import numpy as np

from .simulation import (
    DAG,
    IIDSimulation,
    property_generation,
    set_random_seed,
)
from .partition import (
    discretize,
    load_partition,
    partition_sizes,
    resolve_data_dimension,
)
from .benchmarks import (
    BENCHMARKS,
    get_benchmark_dag,
    get_benchmark_node_names,
)


def get_true_dag(run_config: dict) -> np.ndarray:
    """Return a reproducible B_true — identical result on server and clients.

    Ported verbatim from FedDAG (``fedag/datasets/__init__.py``) so both methods
    are evaluated against the *same* ground-truth adjacency.

    If dataset is 'sachs', 'child', or 'alarm', returns the benchmark DAG.
    If dataset is 'simulation' (or unspecified), generates an Erdos-Renyi graph.
    If dataset is 'custom', loads true_dag.npy from data-dir (own hand-made graphs).
    """
    dataset = str(run_config.get("dataset", "simulation")).lower()
    true_dag_path = os.environ.get("TRUE_DAG_PATH") or run_config.get("true-dag-path")
    if true_dag_path and os.path.exists(str(true_dag_path)):
        p = str(true_dag_path)
        if p.endswith(".csv"):
            import pandas as pd
            return pd.read_csv(p).values.astype(np.float32)
        return np.load(p).astype(np.float32)

    data_dir = str(os.environ.get("DATA_DIR") or run_config.get("data-dir", "") or "")

    # Pre-generated scenarios (Benchmarking-Suite / custom graphs) store their
    # own ground-truth DAG in data-dir; prefer it over regenerating an ER graph.
    if data_dir:
        for fname in ("B_true.npy", "true_dag.npy"):
            candidate = os.path.join(data_dir, fname)
            if os.path.exists(candidate):
                return np.load(candidate).astype(np.float32)

    if dataset == "custom":
        path = os.path.join(data_dir, "true_dag.npy")
        return np.load(path).astype(np.float32)

    if dataset in BENCHMARKS:
        return get_benchmark_dag(dataset)

    d            = int(run_config["num-nodes"])
    graph_degree = float(run_config.get("graph-degree", 1.0))
    graph_seed   = int(run_config.get("graph-seed",    42))
    n_edges      = int(graph_degree * d)

    B_true = DAG.er_graph(
        n_nodes=d,
        n_edges=n_edges,
        weight_range=None,
        seed=graph_seed,
        num_client=1,
    )
    return np.array(B_true, dtype=np.float32)


__all__ = [
    "DAG",
    "IIDSimulation",
    "property_generation",
    "set_random_seed",
    "load_partition",
    "partition_sizes",
    "discretize",
    "resolve_data_dimension",
    "get_true_dag",
    "get_benchmark_dag",
    "get_benchmark_node_names",
    "BENCHMARKS",
]
