"""fedcsl/server_app.py — FedCSL ServerApp with a custom 2-round strategy.

FedCSL has exactly 2 rounds:
  Round 1: receive CN_mask + w_k from each client
           → aggregate Steps 1-3, 1-4, Step 2 → skeleton S*
  Round 2: receive A_k (local oriented DAG) from each client
           → aggregate Eq. 9 + 10 → final DAG

Ground truth and metrics now come from the SHARED harness:
  * ``fedcsl.datasets.get_true_dag``  → same B_true as FedDAG
  * ``fedcsl.evaluation.MetricsDAG``  → same metric code as FedDAG (honest comparison)

The final DAG and B_true are saved as ``dag_final.npy`` / ``test.npy`` in
``output-dir`` (mirrors FedDAG's ``W_final.npy`` / ``test.npy``). The runner
(``scripts/run_experiments.py``) moves them into ``models/<machine>/`` and writes
``results.csv``.
"""

import csv
import json
import os
import time
from pathlib import Path

from fedcsl_hd.server_app import run_fedcsl_hd_server
from dc_fncd.server_app import run_dc_fncd_server

import networkx as nx
import numpy as np
from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MessageType,
    MetricRecord,
    RecordDict,
)
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import Strategy

from fedcsl.config import resolve_run_config
from fedcsl.datasets import BENCHMARKS, get_true_dag
from fedcsl.evaluation import MetricsDAG
from fedcsl.metrics import compute_h
from fedcsl.task import (
    aggregate_neighbors,
    aggregate_orientations,
    build_tgs,
    correct_asymmetric_edges,
    evaluate_dag,
)

app = ServerApp()


def _force_dag_by_cycle_breaking(dag: np.ndarray, edge_support: np.ndarray) -> tuple[np.ndarray, int]:
    """Break cycles by removing the weakest directed edge in each found cycle.

    edge_support[u, v] should encode confidence for keeping edge u->v.
    """
    dag_bin = (np.abs(dag) > 0).astype(np.int8)
    removed = 0

    while True:
        g = nx.DiGraph(dag_bin)
        try:
            cycle = next(nx.simple_cycles(g))
        except StopIteration:
            break

        cycle_edges = list(zip(cycle, cycle[1:] + [cycle[0]]))

        # Remove the weakest edge in the cycle (tie-breaker: lexicographic edge).
        edge_to_remove = min(cycle_edges, key=lambda e: (float(edge_support[e[0], e[1]]), e[0], e[1]))
        dag_bin[edge_to_remove[0], edge_to_remove[1]] = 0
        removed += 1

    return dag_bin.astype(np.float32), removed


def _resolve_output_dir(cfg: dict) -> Path:
    out = str(cfg.get("output-dir", ".")) or "."
    if out == ".":  # not overridden via run-config → allow env override (HPC/runner)
        out = os.environ.get("FEDCSL_OUTPUT_DIR", ".")
    output_dir = Path(out)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _save_and_report(dag: np.ndarray, B_true: np.ndarray, cfg: dict, elapsed: float) -> None:
    """Save artifacts + print the final metric block (MetricsDAG = FedDAG metric)."""
    output_dir = _resolve_output_dir(cfg)

    # Save BEFORE metrics so the model is on disk even if MetricsDAG raises.
    np.save(str(output_dir / "dag_final.npy"), dag.astype(np.float32))
    np.save(str(output_dir / "test.npy"), B_true.astype(np.float32))

    B_est = (np.abs(dag) > 0).astype(float)
    is_dag = bool(compute_h(B_est) < 1e-5)
    m = MetricsDAG(B_est.copy(), B_true.copy().astype(float)).metrics
    legacy = evaluate_dag(dag, B_true)

    sep = "=" * 60
    print("\n" + sep)
    print("  FedCSL - Final Results (MetricsDAG, same metric as FedDAG)")
    print(sep)
    print(f"  dataset   = {cfg.get('dataset')}   nodes = {B_true.shape[0]}   "
          f"clients = {cfg.get('num-clients')}   scheme = {cfg.get('partition-scheme')}")
    print(f"  is_dag    = {is_dag}")
    print(f"  SHD       = {m['shd']}")
    print(f"  TPR       = {m['tpr']:.4f}")
    print(f"  FDR       = {m['fdr']:.4f}")
    print(f"  FPR       = {m['fpr']:.4f}")
    print(f"  F1        = {m['F1']:.4f}")
    print(f"  G-score   = {m['gscore']:.4f}")
    print(f"  Precision = {m['precision']:.4f}")
    print(f"  Recall    = {m['recall']:.4f}")
    print(f"  Time      = {elapsed:.2f} s")
    print(f"  [legacy FedCSL metric] SHD={legacy['SHD']} F1={legacy['F1']:.4f}")
    print(f"  artifacts -> {output_dir / 'dag_final.npy'} , {output_dir / 'test.npy'}")
    print(sep)


def _build_leaderboard(client_timing: dict) -> list[dict]:
    """Combine per-round client timings into one row per client, sorted fastest-first."""
    by_client: dict[int, dict] = {}
    for server_round, entries in client_timing.items():
        for e in entries:
            ci = e["client_idx"]
            row = by_client.setdefault(
                ci, {"client_idx": ci, "engine_idx": e["engine_idx"], "r1_s": 0.0, "r2_s": 0.0}
            )
            row["engine_idx"] = e["engine_idx"]
            if server_round == 1:
                row["r1_s"] = e["time_s"]
            else:
                row["r2_s"] = e["time_s"]

    rows = list(by_client.values())
    for row in rows:
        row["total_s"] = row["r1_s"] + row["r2_s"]
    rows.sort(key=lambda r: r["total_s"])
    for rank, row in enumerate(rows, start=1):
        row["rank"] = rank
    return rows


def _print_leaderboard(rows: list[dict], summary: dict) -> None:
    """Print a F1-style 'lap times' table: fastest client first."""
    sep = "=" * 60
    print("\n" + sep)
    print("  FedCSL - Timing (F1 grid style, fastest first)")
    print(sep)
    print(f"  {'Pos':>3} {'Client':>7} {'Engine':>6} {'R1 (s)':>8} {'R2 (s)':>8} {'Total (s)':>10}")
    for row in rows:
        print(
            f"  {row['rank']:>3} {row['client_idx']:>7} {row['engine_idx']:>6} "
            f"{row['r1_s']:>8.2f} {row['r2_s']:>8.2f} {row['total_s']:>10.2f}"
        )
    print(sep)
    print(f"  Round 1 (wall)        = {summary['round1_wall_s']:.2f} s")
    print(f"  Round 2 (wall)        = {summary['round2_wall_s']:.2f} s")
    print(f"  Train (strategy.start) = {summary['train_elapsed_s']:.2f} s")
    print(f"  Results (metrics+saving) = {summary['results_time_s']:.2f} s")
    print(f"  TOTAL server          = {summary['total_server_s']:.2f} s")
    print(sep)


def _save_timing_report(output_dir: Path, rows: list[dict], summary: dict) -> None:
    """Save the per-client lap times + the run summary into output_dir.

    ``scripts/run_experiments.py`` later moves these next to dag_final.npy
    (timing_clients.csv -> results/<machine>/timing/timing_<model_id>.csv)
    and appends ``summary`` as one row in results/<machine>/timing_summary.csv.
    """
    csv_path = output_dir / "timing_clients.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", "client_idx", "engine_idx", "r1_s", "r2_s", "total_s"])
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    json_path = output_dir / "timing_summary.json"
    with open(json_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"  timing -> {csv_path} , {json_path}")


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Orchestrate FedCSL's 2 rounds."""
    cfg = resolve_run_config(context.run_config)

    if str(cfg.get("algorithm", "fedcsl")) == "fedcsl-hd":
        run_fedcsl_hd_server(grid, context)
        return

    if str(cfg.get("algorithm", "fedcsl")) == "dc-fncd":
        run_dc_fncd_server(grid, context)
        return

    num_rounds = int(cfg.get("num-server-rounds", 2))
    alpha      = float(cfg["alpha"])
    max_k      = int(cfg["max-k"])
    n_clients  = int(cfg["num-clients"])

    # Ground truth from the SHARED source (benchmark DAG or simulated ER graph).
    B_true = get_true_dag(cfg)
    n_vars = B_true.shape[0]

    dataset = str(cfg["dataset"]).lower()
    print(f"[FedCSL] dataset={dataset} n_vars={n_vars} clients={n_clients} "
          f"scheme={cfg.get('partition-scheme')} alpha={alpha} max_k={max_k}")

    strategy = FedCSLStrategy(
        n_vars=n_vars,
        n_clients=n_clients,
        alpha=alpha,
        max_k=max_k,
        ground_truth=B_true,
    )

    t0 = time.time()
    strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord([np.array([])]),
        num_rounds=num_rounds,
    )
    elapsed = time.time() - t0

    dag = strategy.get_dag()
    t_res0 = time.time()
    if dag is not None:
        _save_and_report(dag, B_true, cfg, elapsed)
        results_time = time.time() - t_res0
    else:
        results_time = 0.0
        print("[FedCSL] No final DAG produced — check client logs.")

    # ── Timing report ("F1") saved in output-dir next to dag_final.npy ────────
    client_timing, round_wall = strategy.get_timing()
    rows = _build_leaderboard(client_timing)
    summary = {
        "dataset": cfg.get("dataset"),
        "machine": cfg.get("machine"),
        "num_clients": n_clients,
        "round1_wall_s": round(round_wall.get(1, 0.0), 4),
        "round2_wall_s": round(round_wall.get(2, 0.0), 4),
        "train_elapsed_s": round(elapsed, 4),
        "results_time_s": round(results_time, 4),
        "total_server_s": round(elapsed + results_time, 4),
    }
    _print_leaderboard(rows, summary)
    _save_timing_report(_resolve_output_dir(cfg), rows, summary)


# ══════════════════════════════════════════════════════════════════════════════
# FedCSLStrategy
# ══════════════════════════════════════════════════════════════════════════════

class FedCSLStrategy(Strategy):
    """Custom 2-round strategy for FedCSL (Flower 1.29)."""

    def __init__(self, n_vars, n_clients, alpha=0.01, max_k=3, ground_truth=None):
        super().__init__()
        self.n_vars       = n_vars
        self.n_clients    = n_clients
        self.alpha        = alpha
        self.max_k        = max_k
        self.ground_truth = ground_truth
        self._weights     = None
        self._skeleton    = None
        self._PCs         = None
        self._dag         = None
        self._round_t0      = {}   # server_round -> time.time() at configure_train
        self._round_wall    = {}   # server_round -> seconds (configure_train -> aggregate_train)
        self._client_timing = {}   # server_round -> [{"client_idx", "engine_idx", "time_s"}, ...]

        self._weight_by_client = {}  # client-idx -> round-1 weight

    def configure_train(self, server_round, arrays, config, grid):
        node_ids = list(grid.get_node_ids())
        self._round_t0[server_round] = time.time()

        config["server-round"] = server_round
        config["round"]  = server_round
        config["alpha"]  = self.alpha
        config["max_k"]  = float(self.max_k)
        config["n_vars"] = float(self.n_vars)

        out_arrays = ArrayRecord([np.array([])]) if server_round == 1 \
                    else ArrayRecord([self._skeleton.astype(np.float32)])

        messages = []
        for nid in node_ids:
            content = RecordDict({
                "arrays": out_arrays,
                "config": ConfigRecord(config),
            })
            messages.append(Message(
                content=content,
                message_type=MessageType.TRAIN,
                dst_node_id=nid,
                group_id=str(server_round),
            ))
        return messages

    def aggregate_train(self, server_round, replies):
        if server_round == 1:
            result = self._aggregate_round1(replies)
        else:
            result = self._aggregate_round2(replies)
        self._round_wall[server_round] = time.time() - self._round_t0.get(server_round, time.time())
        return result

    def _record_client_timing(self, server_round, metrics) -> None:
        """Pull client-idx / engine-idx / time-round-s from a client's metrics, if present."""
        if "client-idx" not in metrics or "time-round-s" not in metrics:
            return  # older client without timing instrumentation
        entry = {
            "client_idx": int(metrics["client-idx"]),
            "engine_idx": int(metrics["engine-idx"]) if "engine-idx" in metrics else 0,
            "time_s": float(metrics["time-round-s"]),
        }
        self._client_timing.setdefault(server_round, []).append(entry)

    def get_timing(self) -> tuple[dict, dict]:
        """(client_timing, round_wall) collected across both rounds, for the F1 report."""
        return self._client_timing, self._round_wall

    def _aggregate_round1(self, replies):
        print(f"\n[Server R1] Aggregating neighbours from {len(list(replies))} clients...")

        PCs_all = []
        weights = []
        for result in replies:
            arrays  = result.content["arrays"].to_numpy_ndarrays()
            metrics = result.content["metrics"]
            cn_mask = arrays[0].reshape(self.n_vars, self.n_vars)

            w_k  = float(metrics["weight"])
            pc_k = [set(np.where(cn_mask[i] > 0.5)[0].tolist()) for i in range(self.n_vars)]
            PCs_all.append(pc_k)
            weights.append(w_k)

            self._weight_by_client[int(metrics["client-idx"])] = w_k

            self._record_client_timing(1, metrics)

        W = np.array(weights)
        self._weights = W
        self._PCs     = PCs_all
        print(f"  [Server R1] Weights: {np.round(W, 4)}")

        causal_adjs    = aggregate_neighbors(PCs_all, W, self.n_vars)
        TGS            = build_tgs(causal_adjs, self.n_vars)
        self._skeleton = correct_asymmetric_edges(TGS, W, PCs_all, self.n_vars, len(PCs_all))
        n_edges        = int(self._skeleton.sum() / 2)
        print(f"  [Server R1] Skeleton: {n_edges} edges")

        return ArrayRecord([self._skeleton.astype(np.float32)]), MetricRecord({"n_edges": float(n_edges)})

    def _aggregate_round2(self, replies):
        print("\n  [Server R2] Aggregating orientations...")

        # As = []
        # for result in replies:
        #     arrays  = result.content["arrays"].to_numpy_ndarrays()
        #     metrics = result.content["metrics"]
        #     A_k     = arrays[0].reshape(self.n_vars, self.n_vars)
        #     As.append(A_k)
        #     self._record_client_timing(2, metrics)

        # dag_raw = aggregate_orientations(As, self._weights)

        # # Weighted support used to decide which cycle edge to remove first.
        # edge_support = np.zeros((self.n_vars, self.n_vars), dtype=np.float32)
        # for A_k, w_k in zip(As, self._weights):
        #     edge_support += (A_k > 0.5).astype(np.float32) * float(w_k)


        As = []
        ws = []   # weight of each client, in the same order as As
        for result in replies:
            arrays  = result.content["arrays"].to_numpy_ndarrays()
            metrics = result.content["metrics"]
            A_k     = arrays[0].reshape(self.n_vars, self.n_vars)
            As.append(A_k)
            # match by client-idx: reply order can differ between rounds
            ws.append(self._weight_by_client[int(metrics["client-idx"])])
            self._record_client_timing(2, metrics)
        ws = np.array(ws)

        dag_raw = aggregate_orientations(As, ws)

        # Weighted support used to decide which cycle edge to remove first.
        edge_support = np.zeros((self.n_vars, self.n_vars), dtype=np.float32)
        for A_k, w_k in zip(As, ws):
            edge_support += (A_k > 0.5).astype(np.float32) * float(w_k)






        self._dag, n_removed = _force_dag_by_cycle_breaking(dag_raw, edge_support)
        final_edges = int(self._dag.sum())
        if n_removed > 0:
            print(f"  [Server R2] Removed {n_removed} cycle edge(s) to enforce DAG")
        print(f"  [Server R2] Final DAG: {final_edges} directed edges")

        return ArrayRecord([self._dag.astype(np.float32)]), MetricRecord({"dag_edges": float(final_edges)})

    def configure_evaluate(self, server_round, arrays, config, grid):
        return []

    def aggregate_evaluate(self, server_round, replies):
        return None

    def summary(self) -> None:
        print("FedCSLStrategy — 2 rounds: Neighbor Learning + Orientation")

    def get_dag(self):
        return self._dag
