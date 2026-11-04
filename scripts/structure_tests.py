"""Experiments 1 and 2: FedCSL vs FedCSL-HD on small hand-made graphs (offline).

Experiment 1 (structure tests): collider A -> C <- B, fork A <- B -> C, chain A -> B -> C.
  Only the collider's directions can be identified from data; for fork and chain
  only the skeleton is judged.
Experiment 2 (limitation): chain A -> B -> C -> D -> E with FedCSL-HD's clusters
  forced to [A, B, C] | [D, E]. Is the edge C - D (between the clusters) found?

Fixed before running (experiment plan, 04.11):
  seeds 42..46, 3 clients with 3000 / 4000 / 5000 samples, 3 values per variable,
  each child copies its parent with probability 0.9 (else a random value),
  default alpha / max_k of both algorithms.

Run (from the repo folder):
    python scripts/structure_tests.py
Writes results/structure_tests.csv and prints one line per run.
"""
import csv
import os

import numpy as np

from fedcsl.evaluation import MetricsDAG
from fedcsl.offline import run_fedcsl
from fedcsl_hd.pipeline import run_fedcsl_hd
from fedcsl_hd.stage2 import run_stage2
from fedcsl_hd.stage3 import run_stage3
from fedcsl_hd.stage4 import run_stage4

SEEDS = [42, 43, 44, 45, 46]
CLIENT_SIZES = [3000, 4000, 5000]
N_STATES = 3
KEEP = 0.9


# ---------------------------------------------------------------------------
# Data generation
# ---------------------------------------------------------------------------

def noisy_copy(rng, parent):
    """Child that copies `parent` with probability KEEP, else a random value."""
    random_values = rng.integers(0, N_STATES, len(parent))
    return np.where(rng.random(len(parent)) < KEEP, parent, random_values)


def collider_client(rng, n):
    """A -> C <- B: C copies A or B (45% each), else random."""
    a = rng.integers(0, N_STATES, n)
    b = rng.integers(0, N_STATES, n)
    pick = rng.random(n)
    c = np.where(pick < 0.45, a, np.where(pick < 0.9, b, rng.integers(0, N_STATES, n)))
    return np.column_stack([a, b, c])


def fork_client(rng, n):
    """A <- B -> C."""
    b = rng.integers(0, N_STATES, n)
    a = noisy_copy(rng, b)
    c = noisy_copy(rng, b)
    return np.column_stack([a, b, c])


def chain_client(rng, n, n_vars=3):
    """A -> B -> C (-> D -> E ...)."""
    columns = [rng.integers(0, N_STATES, n)]
    for _ in range(n_vars - 1):
        columns.append(noisy_copy(rng, columns[-1]))
    return np.column_stack(columns)


def make_dag(n_vars, arrows):
    """True DAG from a list of arrows (u, v) meaning u -> v."""
    dag = np.zeros((n_vars, n_vars), dtype=bool)
    for u, v in arrows:
        dag[u, v] = True
    return dag


STRUCTURES = {
    "collider": (collider_client, make_dag(3, [(0, 2), (1, 2)])),
    "fork":     (fork_client,     make_dag(3, [(1, 0), (1, 2)])),
    "chain":    (chain_client,    make_dag(3, [(0, 1), (1, 2)])),
}


def make_clients(make_client, seed):
    """One dataset per client, all drawn from one generator seeded with `seed`."""
    rng = np.random.default_rng(seed)
    client_data = []
    for n in CLIENT_SIZES:
        client_data.append(make_client(rng, n))
    return client_data


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def arrows_of(dag):
    """List of arrows (u, v) in a DAG."""
    n_vars = dag.shape[0]
    result = []
    for u in range(n_vars):
        for v in range(n_vars):
            if dag[u, v]:
                result.append((u, v))
    return result


def evaluate(dag, B_true):
    """SHD, F1, skeleton correct?, collider A -> C <- B found?"""
    dag = dag > 0.5
    m = MetricsDAG(dag.astype(float), B_true.astype(float)).metrics
    skeleton_ok = bool(((dag | dag.T) == (B_true | B_true.T)).all())
    collider_ok = bool(dag[0, 2] and dag[1, 2] and not dag[2, 0] and not dag[2, 1])
    return m["shd"], m["F1"], skeleton_ok, collider_ok, arrows_of(dag)


# ---------------------------------------------------------------------------
# Experiments
# ---------------------------------------------------------------------------

def experiment1(rows):
    for name in STRUCTURES:
        make_client, B_true = STRUCTURES[name]
        for seed in SEEDS:
            client_data = make_clients(make_client, seed)

            results = {
                "FedCSL": run_fedcsl(client_data),
                "FedCSL-HD": run_fedcsl_hd(client_data)[0],     # (dag, clusters)
            }
            for algorithm in results:
                shd, f1, skeleton_ok, collider_ok, arrows = evaluate(results[algorithm], B_true)
                if name != "collider":
                    collider_ok = ""                            # not identifiable -> not judged
                print(f"exp1 {name:8} seed {seed} {algorithm:9} SHD {shd} F1 {f1:.4f} "
                      f"skeleton_ok {skeleton_ok} collider_ok {collider_ok} arrows {arrows}")
                rows.append(["exp1", name, seed, algorithm, shd, round(f1, 4),
                             skeleton_ok, collider_ok, "", arrows])


def experiment2(rows):
    B_true = make_dag(5, [(0, 1), (1, 2), (2, 3), (3, 4)])
    clusters = [[0, 1, 2], [3, 4]]                              # forced: C | D in different clusters

    def chain5(rng, n):
        return chain_client(rng, n, n_vars=5)

    for seed in SEEDS:
        client_data = make_clients(chain5, seed)

        # FedCSL-HD stages 2-4 with the forced clusters (stage 1 skipped)
        skeleton, sepsets = run_stage2(client_data, clusters)
        global_skeleton = run_stage3(client_data, clusters, skeleton, sepsets)
        dag_hd = run_stage4(client_data, global_skeleton)

        results = {"FedCSL": run_fedcsl(client_data), "FedCSL-HD": dag_hd}
        for algorithm in results:
            dag = results[algorithm] > 0.5
            shd, f1, skeleton_ok, _, arrows = evaluate(dag, B_true)
            cd_found = bool(dag[2, 3] or dag[3, 2])
            print(f"exp2 chain5    seed {seed} {algorithm:9} SHD {shd} F1 {f1:.4f} "
                  f"C-D found {cd_found} arrows {arrows}")
            rows.append(["exp2", "chain5", seed, algorithm, shd, round(f1, 4),
                         skeleton_ok, "", cd_found, arrows])


def main():
    rows = []
    experiment1(rows)
    experiment2(rows)

    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "structure_tests.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["experiment", "structure", "seed", "algorithm", "shd", "f1",
                         "skeleton_ok", "collider_ok", "cd_found", "arrows"])
        for row in rows:
            writer.writerow(row)
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
