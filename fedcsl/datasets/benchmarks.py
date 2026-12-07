import logging
import os

import bnlearn as bn
import networkx as nx
import numpy as np
import pandas as pd
from pgmpy.utils import (
    get_example_model,  # fallback for benchmarks not available in bnlearn
)

logger = logging.getLogger(__name__)

# This code works to load the data and the info from the realdatasets using the library bnlearn
# Is really intersting you can find a lot of differents 

# Folder for caching pre-generated arrays to avoid downloads in each Ray worker. Created automatically on first use.
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")) 
_BENCHMARK_CACHE_DIR = os.path.join(_PROJECT_ROOT, "data", "benchmarks")

# Dict of benchmark name to (num_nodes, num_edges) for basic validation. 
BENCHMARK_SPECS: dict[str, tuple[int, int]] = {
    "sachs": (11, 17), # The Sachs dataset has 11 nodes and 17 edges in its DAG structure.
    "child": (20, 25), # The Child dataset has 20 nodes and 25 edges in its DAG structure.
    "alarm": (37, 46), # The Alarm dataset has 37 nodes and 46 edges in its DAG structure.
    # Large bnlearn/bnrepository networks (no real observational data → synthetic
    # samples via CPD sampling). These are BIG: pre-generate their caches once with
    # scripts/prepare_benchmark.py before launching a federated job, otherwise the
    # Ray workers would each download + parse + sample mid-run (slow / racey).
    "pigs": (441, 592),   # 441 nodes, 592 arcs, 5618 parameters.
    "link": (724, 1125),  # 724 nodes, 1125 arcs, 14211 parameters.
}
# Any other bnlearn/bnrepository network name (asia, insurance, hailfinder,
# win95pts, pathfinder, andes, munin, ...) also works via is_benchmark_name()
# below — it just won't have a shape to validate against BENCHMARK_SPECS.


def is_benchmark_name(name: str) -> bool:
    """True for any dataset name that should be treated as a real/bnlearn
    benchmark rather than the synthetic 'simulation' generator. Kept broad on
    purpose so the user can point at any bnlearn/bnrepository network without
    adding it to BENCHMARK_SPECS first — unknown names are simply attempted via
    _load_dag_from_bnlearn's bnlearn/pgmpy fallbacks, which raise a clear error
    if the network truly doesn't exist.
    """
    return str(name).strip().lower() not in ("", "simulation")

# Memory caches to avoid redundant computations within the same process. These are populated on demand.
_dag_cache: dict[str, np.ndarray] = {}
_node_names_cache: dict[str, list[str]] = {}
_data_cache_real: dict[tuple[str, int], np.ndarray] = {}
_bif_model_cache: dict[str, dict] = {}  # name → full bn.import_DAG dict (for sampling)


# Benchmark native from bnlearn (bn.import_DAG works without downloads).
_BNLEARN_NATIVE:           set[str] = {"sachs"}
_BENCHMARKS_WITH_REAL_DATA: set[str] = {"sachs"} # This is real data. For others, we generate synthetic data via CPD sampling.

# Load DAG Structure from bnlearn, with caching and validation
def _load_dag_from_bnlearn(name: str) -> np.ndarray:

    # 1. Disk cache: if we've already generated the structure, load it directly
    os.makedirs(_BENCHMARK_CACHE_DIR, exist_ok=True)
    dag_path = os.path.join(_BENCHMARK_CACHE_DIR, f"{name}_dag.npy")
    names_path = os.path.join(_BENCHMARK_CACHE_DIR, f"{name}_nodes.txt")

    if os.path.exists(dag_path) and os.path.exists(names_path):
        B = np.load(dag_path)
        with open(names_path, "r") as f:
            _node_names_cache[name] = [l.strip() for l in f.readlines()]
        logger.info("Benchmark '%s': DAG structure loaded from disk cache.", name)
        return B

    adjmat_df = None

    # 2. Local .bif file in data/benchmarks/ — avoids pgmpy/pyparsing entirely.
    #    Place child.bif / alarm.bif there (download from bnlearn.com/bnrepository/).
    #    IMPORTANT: use CPD=False — CPD=True triggers pgmpy validation which hangs.
    bif_path = os.path.join(_BENCHMARK_CACHE_DIR, f"{name}.bif")
    if os.path.exists(bif_path):
        logger.info("Benchmark '%s': loading from local .bif (%s).", name, bif_path)
        try:
            model = bn.import_DAG(bif_path, CPD=False, verbose=0)
            if isinstance(model, dict) and model.get("adjmat") is not None:
                adjmat_df = model["adjmat"]
                _bif_model_cache[name] = model  # keep for sampling in _load_benchmark_data
            else:
                logger.warning("Benchmark '%s': bn.import_DAG returned empty dict for local .bif.", name)
        except Exception as e:
            logger.warning("Benchmark '%s': failed loading local .bif (%s: %s).", name, type(e).__name__, e)

    # 3. bnlearn native name (sachs works without a local file)
    if adjmat_df is None and name in _BNLEARN_NATIVE:
        model = bn.import_DAG(name, CPD=False, verbose=0)
        if isinstance(model, dict):
            adjmat_df = model.get("adjmat")

    # 4. Fallback: pgmpy (may hang on pyparsing for child/alarm — last resort)
    if adjmat_df is None:
        logger.info("Using pgmpy for '%s' DAG structure.", name)
        pgmpy_model = get_example_model(name)
        adjmat_df = bn.dag2adjmat(pgmpy_model)

    assert adjmat_df is not None, f"Could not load DAG for '{name}' from any source."
    B = adjmat_df.values.astype(np.float32)
    _node_names_cache[name] = list(adjmat_df.columns)

    # Save to disk so future runs skip all of the above
    np.save(dag_path, B)
    with open(names_path, "w") as f:
        f.write("\n".join(_node_names_cache[name]))
    return B

# Validates that the loaded DAG matches expected properties and logs any discrepancies.
def validate_benchmark(name: str, B: np.ndarray) -> dict:
    
 
    d = B.shape[0]
    n_edges = int(B.sum())

    G = nx.from_numpy_array(B, create_using=nx.DiGraph) # Creates a directed graph from the adjacency matrix
    is_dag = nx.is_directed_acyclic_graph(G) # Checks if the graph is a DAG (no cycles)

    spec = BENCHMARK_SPECS.get(name.lower()) # Gets the expected (num_nodes, num_edges) for this benchmark, if available
    if spec:
        spec_nodes, spec_edges = spec
        matches = (d == spec_nodes) and (n_edges == spec_edges) and is_dag
    else:
        spec_nodes, spec_edges = None, None
        matches = is_dag

    result = {
        "name": name,
        "n_nodes": d,
        "n_edges": n_edges,
        "is_dag": is_dag,
        "matches_spec": matches,
        "spec_nodes": spec_nodes,
        "spec_edges": spec_edges,
    }

    if not is_dag:
        raise RuntimeError(
            f"Benchmark '{name}' is not a DAG. " # Show an error if the loaded structure is not a DAG, since all benchmarks should be DAGs.
            f"Nodes={d}, Edges={n_edges}."
        )

    if spec and not matches: 
        logger.warning(
            "Benchmark '%s': unexpected results. "
            "Waiting: %d nodes, %d edges. Got: %d nodes, %d edges.",
            name, spec_nodes, spec_edges, d, n_edges,
        )

    return result

# Computes evaluation metrics comparing the estimated DAG (B_est) to the true DAG (B_true).
def get_benchmark_dag(name: str) -> np.ndarray:

    key = name.lower()
    if not is_benchmark_name(key):
        raise ValueError(
            f"'{name}' is reserved for the synthetic simulation generator, "
            f"not a benchmark name."
        )

    if key not in _dag_cache:
        B = _load_dag_from_bnlearn(key) 
        stats = validate_benchmark(key, B)
        _dag_cache[key] = B
        logger.info(
            "Benchmark '%s' load: %d nodes, %d edges, DAG=%s",
            key, stats["n_nodes"], stats["n_edges"], stats["is_dag"],
        )

    return _dag_cache[key].copy()

# If a benchmark has node names available, return them. 
# Otherwise, return an empty list. 
# This is used to ensure consistent ordering of variables when loading data.
def get_benchmark_node_names(name: str) -> list[str]:

    key = name.lower()
    if not is_benchmark_name(key):
        return []

    if key not in _node_names_cache:
        get_benchmark_dag(key)
    return list(_node_names_cache.get(key, []))


class _BenchmarkInfo:

    def __init__(self, specs: dict[str, tuple[int, int]]):
        self._specs = specs
        self._loaded: dict[str, dict] = {}

    def __contains__(self, key):
        return is_benchmark_name(key)

    def __getitem__(self, key):
        key = str(key).lower()
        if not is_benchmark_name(key):
            raise KeyError(key)
        if key not in self._loaded:
            B = get_benchmark_dag(key)
            d = B.shape[0]
            nodes = list(range(d))
            edges = list(zip(*np.where(B > 0)))
            self._loaded[key] = {"nodes": nodes, "edges": edges}
        return self._loaded[key]

    def keys(self):
        return self._specs.keys()

    def items(self):
        return ((k, self[k]) for k in self._specs)

    def __iter__(self):
        return iter(self._specs)

    def __len__(self):
        return len(self._specs)

BENCHMARKS = _BenchmarkInfo(BENCHMARK_SPECS)

# It loads the real data for the given benchmark name, 
# applies necessary preprocessing (like reordering columns and encoding categorical variables),
# and returns a partition of the data for the specified client. 
def _load_benchmark_data(name: str, n_total: int = 5000) -> np.ndarray:
    
    key = name.lower()
    cache_key = (key, int(n_total))

    # 1. Cache in memory (keyed by benchmark name AND sample count)
    if cache_key in _data_cache_real:
        return _data_cache_real[cache_key]

    # 2. Disk cache: if we've already generated the data, load it directly
    os.makedirs(_BENCHMARK_CACHE_DIR, exist_ok=True)
    disk_path = os.path.join(_BENCHMARK_CACHE_DIR, f"{key}_{n_total}.npy")
    if os.path.exists(disk_path):
        arr = np.load(disk_path)
        if key in _BENCHMARKS_WITH_REAL_DATA or len(arr) >= n_total:
            _data_cache_real[cache_key] = arr
            logger.info(
                "Benchmark '%s': loaded %d samples from disk cache (%s).",
                key, len(arr), disk_path,
            )
            return arr
        logger.warning(
            "Benchmark '%s': disk cache '%s' has only %d rows (< requested %d) — regenerating.",
            key, disk_path, len(arr), n_total,
        )

    # 3 / 4. For the first time loading: try bnlearn's real data if available,
    #  otherwise generate synthetic data via CPD sampling.
    node_names = get_benchmark_node_names(key)  # check dag in cache and load node names if available

    df: pd.DataFrame | None = None
    if key in _BENCHMARKS_WITH_REAL_DATA:
        try:
            raw = bn.import_example(key, verbose=0)
            df = pd.DataFrame(raw)
            logger.info(
                "Benchmark '%s': real observational data loaded (%d rows).", key, len(df)
            )
        except Exception as e:
            logger.warning(
                "Benchmark '%s': bn.import_example failed (%s). "
                "Falling back to CPD sampling.",
                key, type(e).__name__,
            )

    if df is None:
        # Prefer bnlearn sampling if we have the model loaded from a local .bif
        # (avoids pgmpy which can hang on pyparsing for child/alarm).
        if key in _bif_model_cache:
            logger.info(
                "Benchmark '%s': generating %d samples via bnlearn.sampling.", key, n_total,
            )
            try:
                df = bn.sampling(_bif_model_cache[key], n=n_total, methodtype="bayes", verbose=0)
            except Exception as e:
                logger.warning(
                    "Benchmark '%s': bnlearn.sampling failed (%s). Falling back to pgmpy.",
                    key, type(e).__name__,
                )

    if df is None:
        from pgmpy.sampling import BayesianModelSampling
        logger.info(
            "Benchmark '%s': generating %d samples via pgmpy CPD sampling "
            "(This happens only the first time).", key, n_total,
        )
        pgmpy_model = get_example_model(key)
        sampler = BayesianModelSampling(pgmpy_model)
        df = pd.DataFrame(sampler.forward_sample(size=n_total, show_progress=False))


    if df is None:
        raise RuntimeError(f"Failed to load data for benchmark '{key}'.")

    # Reorder columns according to DAG node names, if available. 
    # This ensures consistent variable ordering across runs.
    if node_names:
        available = [c for c in node_names if c in df.columns]
        df = df[available]

    # Convert any non-numeric column (object, category, bool, ...) to integer codes.
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            df[col] = pd.factorize(df[col])[0]

    arr = df.to_numpy().astype(np.float32)

    # Save to disk for future workers to load directly without any downloads or processing.
    # If you want to make a lot of test... 
    np.save(disk_path, arr)
    logger.info(
        "Benchmark '%s': %d samples, %d variables — guardado en '%s'.",
        key, arr.shape[0], arr.shape[1], disk_path,
    )

    _data_cache_real[cache_key] = arr
    return arr

# Load real data for the specified benchmark and return a partition for the given client.
# If n_samples * num_partitions exceeds the available real data, it uses bootstrapping to sample with replacement.

def load_benchmark_partition(
    partition_id: int,
    num_partitions: int,
    benchmark_name: str,
    n_samples: int = 1000, 
    data_seed: int = 2022, 
) -> tuple[np.ndarray, None]:
   
    _ = get_benchmark_dag(benchmark_name)  # Ensure DAG and node names are loaded and cached.

    n_total = n_samples * num_partitions
    X_real = _load_benchmark_data(benchmark_name, n_total=n_total)
    N_real = len(X_real)
    total_needed = n_samples * num_partitions

    rng = np.random.default_rng(data_seed)

    if total_needed > N_real: # Here bootstrapping is used if the total number of samples needed across all partitions exceeds the available real data.
        logger.warning(
            "Benchmark '%s': need %d samples but only %d real rows — "
            "using bootstrap (replace=True).",
            benchmark_name.lower(), total_needed, N_real,
        )
        indices = rng.choice(N_real, size=total_needed, replace=True)
    else:
        indices = rng.choice(N_real, size=total_needed, replace=False)

    start = partition_id * n_samples
    X_local = X_real[indices[start : start + n_samples]]
    return X_local, None