#!/usr/bin/env python
"""scripts/prepare_benchmark.py — pre-build DAG + data caches for a benchmark.

Large bnlearn / bnrepository networks (e.g. link: 724 nodes / 1125 arcs, pigs:
441 nodes / 592 arcs) are expensive to download, parse and sample. Doing that
LAZILY inside the Ray ClientApp workers during a federated job is slow and racey
(every worker would try the first time). Run this script ONCE — on a node that
has INTERNET access (login node or an interactive `srun`, since pgmpy downloads
the network the first time) and in the `fedcsl-env` conda env — to populate:

    data/benchmarks/<name>_dag.npy        (true DAG adjacency)
    data/benchmarks/<name>_nodes.txt      (node names / column order)
    data/benchmarks/<name>_<n_total>.npy  (sampled categorical data)

Subsequent `flwr run` jobs then just load these from disk (no internet needed on
the compute node).

IMPORTANT: <n_total> = num-samples * num-clients. It MUST match the federated run,
or the run won't find the cache and will regenerate it inside Ray. Defaults here
(6000 * 5 = 30000) match pyproject.toml defaults.

This reuses fedcsl.datasets.benchmarks so the cache is byte-identical to what the
runtime would produce (same node ordering, same loader fallback chain:
local .bif -> bnlearn native -> pgmpy download).

Examples:
    python scripts/prepare_benchmark.py --dataset pigs link
    python scripts/prepare_benchmark.py --dataset pigs --num-samples 6000 --num-clients 5
    python scripts/prepare_benchmark.py --dataset link --n-total 30000
"""

import argparse
import os
import sys
import time

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

# Quieten the (very chatty) benchmark loader to INFO so progress is visible.
import logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")

from fedcsl.datasets.benchmarks import (  # noqa: E402
    BENCHMARK_SPECS,
    _load_benchmark_data,
    get_benchmark_dag,
    validate_benchmark,
)


def prepare(name: str, n_total: int) -> bool:
    key = name.lower()
    if key not in BENCHMARK_SPECS:
        print(f"  [SKIP] '{name}' is not in BENCHMARK_SPECS {list(BENCHMARK_SPECS)}")
        return False

    print(f"\n=== {key}  (target n_total={n_total} rows) ===")
    t0 = time.time()

    # 1) DAG structure -> writes <key>_dag.npy + <key>_nodes.txt
    B = get_benchmark_dag(key)
    stats = validate_benchmark(key, B)
    spec = BENCHMARK_SPECS[key]
    ok_struct = stats["matches_spec"]
    print(f"  DAG : {stats['n_nodes']} nodes, {stats['n_edges']} edges, "
          f"is_dag={stats['is_dag']}  (spec={spec[0]} nodes / {spec[1]} edges) "
          f"-> {'OK' if ok_struct else 'MISMATCH (revisar)'}")

    # 2) Sampled data -> writes <key>_<n_total>.npy
    X = _load_benchmark_data(key, n_total=n_total)
    print(f"  data: {X.shape[0]} rows x {X.shape[1]} vars cached "
          f"({time.time() - t0:.1f}s total)")
    return True


def main() -> None:
    p = argparse.ArgumentParser(description="Pre-build benchmark DAG + data caches.")
    p.add_argument("--dataset", nargs="+", required=True,
                   help="one or more benchmark names, e.g. --dataset pigs link")
    p.add_argument("--num-samples", type=int, default=6000,
                   help="per-client samples (default 6000, matches pyproject.toml)")
    p.add_argument("--num-clients", type=int, default=5,
                   help="number of clients (default 5)")
    p.add_argument("--n-total", type=int, default=None,
                   help="override total rows; default = num-samples * num-clients")
    args = p.parse_args()

    n_total = args.n_total if args.n_total else args.num_samples * args.num_clients
    print(f"Pre-generating caches into {os.path.join(PROJECT_DIR, 'data', 'benchmarks')}")
    print(f"n_total = {n_total}  (== num-samples * num-clients; must match the run)")

    done = []
    for ds in args.dataset:
        if prepare(ds, n_total):
            done.append(ds.lower())

    print(f"\nDone. Cached: {', '.join(done) if done else '(none)'}")
    if done:
        print("Now launch the federated job with the SAME num-samples / num-clients.")


if __name__ == "__main__":
    main()
