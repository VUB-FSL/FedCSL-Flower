# fedcsl/datasets/__init__.py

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
    """
    dataset = str(run_config.get("dataset", "simulation")).lower()

    if dataset in BENCHMARKS:
        return get_benchmark_dag(dataset)

    d            = int(run_config["num-nodes"])
    graph_degree = float(run_config.get("graph-degree", 2.0))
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
    "get_true_dag",
    "get_benchmark_dag",
    "get_benchmark_node_names",
    "BENCHMARKS",
]
