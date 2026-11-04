"""Experiments 1 and 2 in Flower, compared with the offline results.

Same graphs, seeds and settings as scripts/structure_tests.py (imported from
there). For every structure and seed:
  1. write the client data + true DAG to data/structure_tests/<name>_seed<seed>/
     (client_<k>.npy, true_dag.npy), loaded by Flower with dataset='custom';
  2. run FedCSL and FedCSL-HD with `flwr run` (FedCSL-HD with forced clusters
     for experiment 2);
  3. load the Flower DAG (dag_final.npy) and compare it with the offline DAG on
     the same data -> "same_as_offline" must be True everywhere.

Run (from the repo folder, takes ~20 min):
    python scripts/structure_tests_flower.py
Writes results/structure_tests_flower.csv. Do not commit data/structure_tests/.
"""
import csv
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from structure_tests import (  # noqa: E402  (same graphs and settings as the offline run)
    SEEDS,
    STRUCTURES,
    chain_client,
    evaluate,
    make_clients,
    make_dag,
)

from fedcsl.offline import run_fedcsl  # noqa: E402
from fedcsl_hd.pipeline import run_fedcsl_hd  # noqa: E402
from fedcsl_hd.stage2 import run_stage2  # noqa: E402
from fedcsl_hd.stage3 import run_stage3  # noqa: E402
from fedcsl_hd.stage4 import run_stage4  # noqa: E402

DATA_ROOT = os.path.abspath(os.path.join("data", "structure_tests"))
CHAIN5_CLUSTERS = [[0, 1, 2], [3, 4]]


def write_data(folder, client_data, B_true):
    """client_<k>.npy for every client + true_dag.npy."""
    os.makedirs(folder, exist_ok=True)
    for k in range(len(client_data)):
        np.save(os.path.join(folder, f"client_{k}.npy"), client_data[k].astype(np.float32))
    np.save(os.path.join(folder, "true_dag.npy"), B_true.astype(np.float32))


def run_flower(folder, algorithm, n_clients, clusters_text=""):
    """One `flwr run` on the data in `folder`; returns the final DAG (bool matrix)."""
    out_dir = os.path.join(folder, algorithm)
    os.makedirs(out_dir, exist_ok=True)

    # forward slashes: Windows backslashes inside the run-config string are not needed
    run_config = (f"algorithm='{algorithm}' dataset='custom' num-clients={n_clients} "
                  f"data-dir='{folder.replace(os.sep, '/')}' "
                  f"output-dir='{out_dir.replace(os.sep, '/')}'")
    if clusters_text != "":
        run_config += f" clusters='{clusters_text}'"

    command = ["flwr", "run", ".", "--run-config", run_config,
               "--federation-config", f"num-supernodes={n_clients}", "--stream"]

    # Flower prints emojis; when its output is captured on Windows the default
    # encoding cannot write them and flwr crashes -> force UTF-8 for the process
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(command, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", env=env)

    dag_path = os.path.join(out_dir, "dag_final.npy")
    if result.returncode != 0 or not os.path.exists(dag_path):
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        raise RuntimeError(f"Flower run failed: {algorithm} on {folder}")
    dag = np.load(dag_path) > 0.5
    os.remove(dag_path)                   # so a failed later run cannot reuse an old file
    return dag


def offline_dag(name, algorithm, client_data):
    """The offline DAG for the same data (as in scripts/structure_tests.py)."""
    if algorithm == "fedcsl":
        return run_fedcsl(client_data) > 0.5
    if name == "chain5":
        skeleton, sepsets = run_stage2(client_data, CHAIN5_CLUSTERS)
        global_skeleton = run_stage3(client_data, CHAIN5_CLUSTERS, skeleton, sepsets)
        return run_stage4(client_data, global_skeleton) > 0.5
    return run_fedcsl_hd(client_data)[0] > 0.5


def main():
    def chain5(rng, n):
        return chain_client(rng, n, n_vars=5)

    cases = {}
    for name in STRUCTURES:
        cases[name] = STRUCTURES[name]
    cases["chain5"] = (chain5, make_dag(5, [(0, 1), (1, 2), (2, 3), (3, 4)]))

    rows = []
    for name in cases:
        make_client, B_true = cases[name]
        for seed in SEEDS:
            client_data = make_clients(make_client, seed)
            folder = os.path.join(DATA_ROOT, f"{name}_seed{seed}")
            write_data(folder, client_data, B_true)

            for algorithm in ["fedcsl", "fedcsl-hd"]:
                clusters_text = ""
                if name == "chain5" and algorithm == "fedcsl-hd":
                    clusters_text = "0,1,2|3,4"

                dag = run_flower(folder, algorithm, len(client_data), clusters_text)
                same = bool((dag == offline_dag(name, algorithm, client_data)).all())

                shd, f1, skeleton_ok, collider_ok, arrows = evaluate(dag, B_true)
                cd_found = bool(dag[2, 3] or dag[3, 2]) if name == "chain5" else ""
                if name != "collider":
                    collider_ok = ""
                print(f"{name:8} seed {seed} {algorithm:9} SHD {shd} F1 {f1:.4f} "
                      f"skeleton_ok {skeleton_ok} collider_ok {collider_ok} cd_found {cd_found} "
                      f"same_as_offline {same} arrows {arrows}")
                rows.append([name, seed, algorithm, shd, round(f1, 4), skeleton_ok,
                             collider_ok, cd_found, same, arrows])

    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", "structure_tests_flower.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["structure", "seed", "algorithm", "shd", "f1", "skeleton_ok",
                         "collider_ok", "cd_found", "same_as_offline", "arrows"])
        for row in rows:
            writer.writerow(row)
    n_same = sum(1 for row in rows if row[8])
    print(f"\nsame as offline: {n_same} / {len(rows)} runs")
    print(f"written {path}")


if __name__ == "__main__":
    main()
