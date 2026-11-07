"""Experiment 4, Child: the FedCSL paper's setup on the authors' own data.

Data and ground truth from Guo's FedCSL repository (MATLAB example):
  dataset/Child_5000samples.txt  5000 x 20, 0-based codes
  dataset/Child_graph.txt        true DAG, same variable order as the data
  (checked: same graph as the repo's child_dag.npy, only the variable order differs)

Split exactly like split_dataset.m: consecutive rows in file order, client
sizes by the arithmetic rule (Eq. 11); leftover rows are not used (as in MATLAB).
Clients: 2 / 3 / 5 / 8 / 12, as in the paper. No randomness (fixed data, fixed
split) -> one run per client count; seeds do not apply.

Metrics: MetricsDAG (used for all our results) and a Python port of the
authors' eva_DAG.m (used for the paper's numbers), side by side.

Run from the FedCSL-Flower folder (Flower runs, ~10-15 min):
    python scripts/paper_child.py "C:\\...\\FedCSL\\FedCSL-code (matlab)\\dataset"
    python scripts/paper_child.py data/paper_data Insurance   (other datasets, same setup)
Writes results/paper_child.csv. Do not commit data/paper_child/.
"""
import csv
import os
import re
import subprocess
import sys

import numpy as np

from fedcsl.evaluation import MetricsDAG

CLIENT_COUNTS = [2, 3, 5, 8, 12]


# ---------------------------------------------------------------------------
# Split and metric, ported from the authors' MATLAB code
# ---------------------------------------------------------------------------

def split_dataset(data, num_client):
    """Port of split_dataset.m: consecutive rows, arithmetic progression of sizes."""
    n = data.shape[0]
    n1 = n // (2 * num_client)
    d = (2 * (n - num_client * n1)) // (num_client * (num_client - 1))
    datasets = []
    start = 0
    for i in range(num_client):
        size = n1 + d * i
        datasets.append(data[start:start + size])
        start += size
    return datasets


def eva_dag(true_dag, learned_dag):
    """Port of eva_DAG.m (SHD with its parts, arrowhead precision / recall / F1).

    Written per pair of variables; gives the same counts as the MATLAB loop:
      missing   : true edge, nothing learned
      extra     : no true edge, something learned (one or both directions)
      reverse   : true i -> j, learned only j -> i
      undirected: true one direction, learned both directions
    """
    true_dag = np.asarray(true_dag) > 0
    learned_dag = np.asarray(learned_dag) > 0
    d = true_dag.shape[0]

    miss = extra = reverse = undirected = 0
    for i in range(d):
        for j in range(i + 1, d):
            t = (true_dag[i, j], true_dag[j, i])
            le = (learned_dag[i, j], learned_dag[j, i])
            if t == le:
                continue
            true_edge = t[0] or t[1]
            learned_edge = le[0] or le[1]
            if true_edge and not learned_edge:
                miss += 1
            elif not true_edge:
                extra += 1
            elif le[0] and le[1]:
                undirected += 1
            else:
                reverse += 1
    shd = extra + miss + reverse + undirected

    tp = int((true_dag & learned_dag).sum())
    fn = int((true_dag & ~learned_dag).sum())
    fp = int((~true_dag & learned_dag).sum())
    if tp + fp == 0:
        precision = 1.0 if fn == 0 else 0.0
    else:
        precision = tp / (tp + fp)
    if tp + fn == 0:
        recall = 1.0 if fp == 0 else 0.0
    else:
        recall = tp / (tp + fn)
    if precision + recall == 0:
        f1 = 0.0
    else:
        f1 = 2 * precision * recall / (precision + recall)
    return {"shd": shd, "miss": miss, "extra": extra, "reverse": reverse,
            "undirected": undirected, "ar_f1": f1}


# ---------------------------------------------------------------------------
# Flower run
# ---------------------------------------------------------------------------

def run_flower(folder, algorithm, n_clients):
    """One `flwr run` on the client files in `folder`; returns (DAG, server time in s)."""

    out_dir = os.path.join(folder, algorithm)
    os.makedirs(out_dir, exist_ok=True)
    run_config = (f"algorithm='{algorithm}' dataset='custom' num-clients={n_clients} "
                  f"data-dir='{folder.replace(os.sep, '/')}' "
                  f"output-dir='{out_dir.replace(os.sep, '/')}'")
    command = ["flwr", "run", ".", "--run-config", run_config,
               "--federation-config", f"num-supernodes={n_clients}", "--stream"]

    # Flower prints emojis -> force UTF-8 when its output is captured (Windows)
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    result = subprocess.run(command, capture_output=True, text=True,
                            encoding="utf-8", errors="replace", env=env)

    dag_path = os.path.join(out_dir, "dag_final.npy")
    if result.returncode != 0 or not os.path.exists(dag_path):
        print(result.stdout[-3000:])
        print(result.stderr[-3000:])
        raise RuntimeError(f"Flower run failed: {algorithm}, {n_clients} clients")
    dag = np.load(dag_path) > 0.5
    os.remove(dag_path)

    match = re.search(r"Time\s+=\s+([\d.]+)\s*s", result.stdout)
    elapsed = float(match.group(1)) if match else float("nan")
    return dag, elapsed


def main():
    dataset_dir = sys.argv[1]
    name = sys.argv[2] if len(sys.argv) > 2 else "Child"   # file prefix, e.g. Insurance
    data_root = os.path.abspath(os.path.join("data", f"paper_{name.lower()}"))
    data = np.rint(np.loadtxt(os.path.join(dataset_dir, f"{name}_5000samples.txt"))).astype(int)
    B_true = np.loadtxt(os.path.join(dataset_dir, f"{name}_graph.txt")) > 0

    print(f"data {data.shape}, true edges {int(B_true.sum())}")

    rows = []
    for m in CLIENT_COUNTS:
        client_data = split_dataset(data, m)
        sizes = [len(c) for c in client_data]

        folder = os.path.join(data_root, f"clients{m}")
        os.makedirs(folder, exist_ok=True)
        for k in range(m):
            np.save(os.path.join(folder, f"client_{k}.npy"), client_data[k].astype(np.float32))
        np.save(os.path.join(folder, "true_dag.npy"), B_true.astype(np.float32))

        for algorithm in ["fedcsl", "fedcsl-hd"]:
            dag, elapsed = run_flower(folder, algorithm, m)
            md = MetricsDAG(dag.astype(float), B_true.astype(float)).metrics
            ev = eva_dag(B_true, dag)
            print(f"{m:2} clients {sizes} {algorithm:9} MetricsDAG SHD {md['shd']} F1 {md['F1']:.4f} | "
                  f"eva_DAG SHD {ev['shd']} (miss {ev['miss']}, extra {ev['extra']}, "
                  f"reverse {ev['reverse']}) ar_F1 {ev['ar_f1']:.4f} | time {elapsed:.1f} s")
            rows.append([m, algorithm, md["shd"], round(md["F1"], 4), ev["shd"], ev["miss"],
                         ev["extra"], ev["reverse"], ev["undirected"], round(ev["ar_f1"], 4),
                         elapsed])

    os.makedirs("results", exist_ok=True)
    path = os.path.join("results", f"paper_{name.lower()}.csv")
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clients", "algorithm", "shd_metricsdag", "f1_metricsdag", "shd_eva",
                         "miss", "extra", "reverse", "undirected", "ar_f1", "time_s"])
        for row in rows:
            writer.writerow(row)
    print(f"\nwritten {path}")


if __name__ == "__main__":
    main()
