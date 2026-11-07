"""Generate the FedCSL paper datasets in Guo's format.

For each network: sample N_SAMPLES rows with a fixed seed and save
    <Name>_5000samples.txt   data, one row per sample, integer codes starting at 0
    <Name>_graph.txt         true DAG, B[i, j] = 1 means i -> j
Same column order in both files (the node order used by benchmarks.py).

Does not touch benchmarks.py or its cache. Outputs are not committed.

Run from the FedCSL-Flower folder (seed optional, default 0):
    python scripts/make_paper_data.py data/paper_data
    python scripts/make_paper_data.py data/paper_data_seed42 42
"""
import os
import sys

import numpy as np
from pgmpy.sampling import BayesianModelSampling
from pgmpy.utils import get_example_model

from fedcsl.datasets.benchmarks import get_benchmark_dag, get_benchmark_node_names

# Fixed before running, do not change after seeing results.
NETWORKS = ["insurance", "alarm", "pigs"]   # Gene: source still unknown (not in bnlearn/pgmpy)
N_SAMPLES = 5000
DEFAULT_SEED = 0   # first run; the plan's seeds 42-46 are passed as argument


def sample_network(name, seed):
    """Return (data, true_dag) for one network, columns in benchmarks.py node order."""
    true_dag = get_benchmark_dag(name)          # same graph as the rest of the repo
    node_names = get_benchmark_node_names(name)

    model = get_example_model(name)             # pgmpy model with CPDs
    sampler = BayesianModelSampling(model)
    df = sampler.forward_sample(size=N_SAMPLES, seed=seed, show_progress=False)

    # Every node of the true DAG must be a column of the sample.
    for col in node_names:
        assert col in df.columns, f"{name}: node '{col}' missing from the sample"
    df = df[node_names]

    data = np.zeros((N_SAMPLES, len(node_names)), dtype=int)
    for j in range(len(node_names)):
        col = node_names[j]
        # Code each state by its position in the CPD's state list, so the codes
        # do not depend on which values happen to appear first in the sample.
        states = list(model.get_cpds(col).state_names[col])
        values = df[col].tolist()
        for i in range(N_SAMPLES):
            data[i, j] = states.index(values[i])

    return data, true_dag


def main(out_dir, seed):
    os.makedirs(out_dir, exist_ok=True)
    for name in NETWORKS:
        data, true_dag = sample_network(name, seed)
        title = name.capitalize()
        np.savetxt(os.path.join(out_dir, f"{title}_5000samples.txt"), data, fmt="%d")
        np.savetxt(os.path.join(out_dir, f"{title}_graph.txt"), true_dag, fmt="%d")
        print(f"{name}: {data.shape[0]} samples, {data.shape[1]} vars, "
              f"{int(true_dag.sum())} edges")


if __name__ == "__main__":
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_SEED
    main(sys.argv[1], seed)
