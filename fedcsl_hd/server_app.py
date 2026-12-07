"""
FedCSL-HD server side in Flower (called from fedcsl/server_app.py when
algorithm = "fedcsl-hd").

Same Strategy pattern as FedCSLStrategy: every round is one stage.
configure_train tells the clients which stage to run (config "stage"),
aggregate_train combines their replies with the server functions of the
offline version (stage1.py, stage2.py, stage3.py, aggregate_server.py).

Rounds:
  stage1                    only if clustering is used
  stage2 level 0..max_sx    one round per PC level
  stage3-hiton              candidates -> boundary points
  stage3-skeleton           client global skeletons -> vote, agreed edges + conflicts
  stage3-conflict           client votes on the conflicts -> global skeleton
  stage4                    client DAGs -> vote per direction -> final DAG

At the end, the final DAG is evaluated with MetricsDAG (same metric code as
FedCSL) and saved as dag_final.npy / test.npy in output-dir.
"""
import os
import time
from pathlib import Path

import numpy as np
from flwr.app import ArrayRecord, ConfigRecord, Message, MessageType, MetricRecord, RecordDict
from flwr.serverapp.strategy import Strategy

from fedcsl.config import resolve_run_config
from fedcsl.datasets import get_true_dag
from fedcsl.evaluation import MetricsDAG
from fedcsl_hd.aggregate_server import client_weight, merge_skeletons
from fedcsl_hd.stage1 import unified_clusters
from fedcsl_hd.stage2 import cluster_start_skeleton
from fedcsl_hd.stage3 import boundary_points, candidate_nodes, cluster_labels, vote_matrix
from fedcsl_hd.stage4 import break_cycles, is_dag, orient_edges


def run_fedcsl_hd_server(grid, context):
    """Entry point, replaces FedCSL's main() when algorithm = "fedcsl-hd"."""
    cfg = resolve_run_config(context.run_config)

    B_true = get_true_dag(cfg)                    # only used for the report at the end
    n_vars = B_true.shape[0]

    clustering = str(cfg.get("clustering", "auto"))
    min_vars = int(cfg.get("min-vars", 25))
    if clustering == "auto":                      # same rule as run_stage1
        if n_vars <= min_vars:
            clustering = "none"
        else:
            clustering = "pef"

    # optional: force the clusters (experiments), e.g. clusters = "0,1,2|3,4" -> no stage 1
    forced_clusters = _parse_clusters(str(cfg.get("clusters", "")))
    if forced_clusters is not None:
        clustering = "fixed"

    strategy = FedCSLHDStrategy(
        n_vars=n_vars,
        clustering=clustering,
        k_max=int(cfg.get("k-max", 20)),
        alpha=float(cfg["alpha"]),
        max_sx=int(cfg.get("max-sx", 3)),
        max_k=int(cfg["max-k"]),
        forced_clusters=forced_clusters,
    )
    print(f"[FedCSL-HD] dataset={cfg.get('dataset')} n_vars={n_vars} clients={cfg.get('num-clients')} "
          f"clustering={clustering} rounds={len(strategy.stages)}")

    t0 = time.time()
    strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord([np.array([])]),
        num_rounds=len(strategy.stages),
    )
    elapsed = time.time() - t0

    print("\n" + "=" * 60)
    print(f"  clusters = {strategy.clusters}")
    _report_skeleton("stage 2 skeleton", strategy.skeleton, B_true)
    _report_skeleton("stage 3 global skeleton", strategy.global_skeleton, B_true)
    print("=" * 60)

    _save_and_report(strategy.dag, B_true, cfg, elapsed)


def _parse_clusters(text):
    """'0,1,2|3,4' -> [[0, 1, 2], [3, 4]]; empty text -> None (no forced clusters)."""
    if text.strip() == "":
        return None
    clusters = []
    for group in text.split("|"):
        cluster = []
        for v in group.split(","):
            cluster.append(int(v))
        clusters.append(cluster)
    return clusters


def _output_dir(cfg):
    """Same output folder rule as FedCSL (OUTPUT_DIR, output-dir, or FEDCSL_OUTPUT_DIR)."""
    env_out = os.environ.get("OUTPUT_DIR")
    if env_out:
        out = env_out
    else:
        out = str(cfg.get("output-dir", ".")) or "."
        if out == ".":
            out = os.environ.get("FEDCSL_OUTPUT_DIR", ".")
    output_dir = Path(out)
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _save_and_report(dag, B_true, cfg, elapsed):
    """Save the final DAG and print the metrics (MetricsDAG, same as FedCSL).

    Own copy instead of importing FedCSL's _save_and_report: fedcsl/server_app.py
    imports this file, so importing back would be a circular import.
    """
    output_dir = _output_dir(cfg)

    # save first, so the result is on disk even if the metrics fail
    np.save(str(output_dir / "dag_final.npy"), dag.astype(np.float32))
    np.save(str(output_dir / "test.npy"), B_true.astype(np.float32))

    B_est = dag.astype(float)
    m = MetricsDAG(B_est.copy(), B_true.copy().astype(float)).metrics

    sep = "=" * 60
    print("\n" + sep)
    print("  FedCSL-HD - Final Results (MetricsDAG, same metric as FedCSL)")
    print(sep)
    print(f"  dataset   = {cfg.get('dataset')}   nodes = {B_true.shape[0]}   "
          f"clients = {cfg.get('num-clients')}   scheme = {cfg.get('partition-scheme')}")
    print(f"  is_dag    = {is_dag(dag)}")
    print(f"  SHD       = {m['shd']}")
    print(f"  TPR       = {m['tpr']:.4f}")
    print(f"  FDR       = {m['fdr']:.4f}")
    print(f"  F1        = {m['F1']:.4f}")
    print(f"  Precision = {m['precision']:.4f}")
    print(f"  Recall    = {m['recall']:.4f}")
    print(f"  Time      = {elapsed:.2f} s")
    print(f"  artifacts -> {output_dir / 'dag_final.npy'} , {output_dir / 'test.npy'}")
    print(sep)


def _report_skeleton(name, skel, B_true):
    """Compare a skeleton with the true skeleton (same numbers as the tests)."""
    true_skel = (B_true > 0) | (B_true > 0).T
    n_vars = skel.shape[0]
    pairs = [(x, y) for x in range(n_vars) for y in range(x + 1, n_vars)]
    missing = [p for p in pairs if true_skel[p] and not skel[p]]
    extra = [p for p in pairs if skel[p] and not true_skel[p]]
    print(f"  {name}: true edges {int(true_skel.sum() // 2)}, found {int(skel.sum() // 2)}, "
          f"missing {len(missing)} {missing}, extra {len(extra)} {extra}")


class FedCSLHDStrategy(Strategy):
    """One round per stage; the stage is sent to the clients in the config."""

    def __init__(self, n_vars, clustering, k_max, alpha, max_sx, max_k, forced_clusters=None):
        super().__init__()
        self.n_vars = n_vars
        self.k_max = k_max
        self.alpha = alpha
        self.max_k = max_k

        # list of (stage, level), one entry per round
        self.stages = []
        if clustering == "pef":
            self.stages.append(("stage1", -1))
        for level in range(max_sx + 1):
            self.stages.append(("stage2", level))
        self.stages.append(("stage3-hiton", -1))
        self.stages.append(("stage3-skeleton", -1))
        self.stages.append(("stage3-conflict", -1))
        self.stages.append(("stage4", -1))

        # results that later rounds build on
        if clustering == "pef":
            self.clusters = None                      # set after stage 1
        elif clustering == "fixed":
            self.clusters = forced_clusters           # forced from the config (experiments)
        else:
            self.clusters = [list(range(n_vars))]     # no clustering: one group
        self.skeleton = None                          # stage 2 skeleton
        self.candidates = []                          # stage 3: impNode
        self.boundary = []                            # stage 3: boundary points
        self.agreed = None                            # stage 3: edges kept in both directions
        self.conflicts = []                           # stage 3: pairs kept in one direction only
        self.global_skeleton = None                   # stage 3 result
        self.dag = None                               # stage 4 result (final DAG)

    # -- server -> clients ---------------------------------------------------

    def configure_train(self, server_round, arrays, config, grid):
        stage, level = self.stages[server_round - 1]
        config["stage"] = stage
        config["level"] = float(level)
        config["n-vars"] = float(self.n_vars)
        config["k-max"] = float(self.k_max)
        config["alpha"] = float(self.alpha)
        config["max-k"] = float(self.max_k)

        skeleton = None
        if self.skeleton is not None:
            skeleton = self.skeleton.astype(np.float32)
        boundary = np.array(self.boundary, dtype=np.float32)

        if stage == "stage1":
            out_list = [np.array([])]
        elif stage == "stage2":
            if level == 0:
                # first PC level: complete graph inside each cluster
                self.skeleton = cluster_start_skeleton(self.clusters, self.n_vars)
                skeleton = self.skeleton.astype(np.float32)
            out_list = [skeleton]
        elif stage == "stage3-hiton":
            self.candidates = candidate_nodes(self.skeleton)
            out_list = [np.array(self.candidates, dtype=np.float32)]
        elif stage == "stage3-skeleton":
            out_list = [skeleton, boundary]
        elif stage == "stage3-conflict":
            flat_pairs = []
            for u, v in self.conflicts:
                flat_pairs.append(u)
                flat_pairs.append(v)
            out_list = [skeleton, boundary, np.array(flat_pairs, dtype=np.float32)]
        else:  # stage4
            out_list = [self.global_skeleton.astype(np.float32)]

        out_arrays = ArrayRecord(out_list)
        messages = []
        for nid in grid.get_node_ids():
            content = RecordDict({"arrays": out_arrays, "config": ConfigRecord(config)})
            messages.append(Message(
                content=content,
                message_type=MessageType.TRAIN,
                dst_node_id=nid,
                group_id=str(server_round),
            ))
        return messages

    # -- clients -> server ---------------------------------------------------

    def aggregate_train(self, server_round, replies):
        stage, level = self.stages[server_round - 1]

        # collect every client's array and sample count
        results = []          # list of (array, n_samples)
        for reply in replies:
            if reply.has_error():
                print(f"  [Server] round {server_round}: a client returned an error: {reply.error}")
                continue
            array = reply.content["arrays"].to_numpy_ndarrays()[0]
            n_samples = int(reply.content["metrics"]["num-examples"])
            results.append((array, n_samples))

        all_n_samples = []
        for _, n_samples in results:
            all_n_samples.append(n_samples)

        if stage == "stage1":
            all_labels = []
            for array, _ in results:
                labels = []
                for value in array:
                    labels.append(int(value))
                all_labels.append(labels)
            self.clusters = unified_clusters(all_labels, all_n_samples)
            print(f"  [Server] stage1: {len(self.clusters)} unified clusters")

        elif stage == "stage2":
            skeletons = []
            weights = []
            for array, n_samples in results:
                skeletons.append(array.reshape(self.n_vars, self.n_vars) > 0.5)
                weights.append(client_weight(n_samples))
            self.skeleton = merge_skeletons(skeletons, weights)
            print(f"  [Server] stage2 level {level}: {int(self.skeleton.sum() // 2)} edges after vote")

        elif stage == "stage3-hiton":
            # rebuild each client's neighbour sets of the candidates from its matrix
            all_pc_sets = []
            for array, _ in results:
                pc_matrix = array.reshape(self.n_vars, self.n_vars)
                pc_sets = {}
                for u in self.candidates:
                    pc_sets[u] = []
                    for v in range(self.n_vars):
                        if pc_matrix[u, v] > 0.5:
                            pc_sets[u].append(v)
                all_pc_sets.append(pc_sets)
            labels = cluster_labels(self.clusters, self.n_vars)
            self.boundary = boundary_points(self.candidates, all_pc_sets, labels, all_n_samples)
            print(f"  [Server] stage3-hiton: {len(self.candidates)} candidates, "
                  f"{len(self.boundary)} boundary points")

        elif stage == "stage3-skeleton":
            skeletons = []
            for array, _ in results:
                skeletons.append(array.reshape(self.n_vars, self.n_vars) > 0.5)
            totals = vote_matrix(skeletons, all_n_samples)

            # agreed edges (both directions kept) and conflicts (one direction only),
            # the server part of repair_conflicts in stage3.py
            self.agreed = np.zeros((self.n_vars, self.n_vars), dtype=bool)
            self.conflicts = []
            for u in range(self.n_vars):
                for v in range(u + 1, self.n_vars):
                    uv_kept = totals[u, v] > 0
                    vu_kept = totals[v, u] > 0
                    if uv_kept and vu_kept:
                        self.agreed[u, v] = True
                        self.agreed[v, u] = True
                    elif uv_kept or vu_kept:
                        self.conflicts.append((u, v))
            print(f"  [Server] stage3-skeleton: {int(self.agreed.sum() // 2)} agreed edges, "
                  f"{len(self.conflicts)} conflicts")

        elif stage == "stage3-conflict":
            # weighted vote per conflicting pair; keep the edge if the total > 0
            self.global_skeleton = self.agreed.copy()
            for k in range(len(self.conflicts)):
                u, v = self.conflicts[k]
                total = 0.0
                for array, n_samples in results:
                    w = client_weight(n_samples)
                    if array[k] > 0.5:
                        total += w
                    else:
                        total -= w
                if total > 0:
                    self.global_skeleton[u, v] = True
                    self.global_skeleton[v, u] = True
            print(f"  [Server] stage3-conflict: global skeleton {int(self.global_skeleton.sum() // 2)} edges")

        else:  # stage4
            # weighted vote per direction, then keep the direction with more votes (stage4.py)
            dags = []
            for array, _ in results:
                dags.append(array.reshape(self.n_vars, self.n_vars) > 0.5)
            totals = vote_matrix(dags, all_n_samples)
            total_weight = sum(client_weight(n) for n in all_n_samples)
            dag_raw = orient_edges(totals, self.global_skeleton, total_weight=total_weight)
            self.dag = break_cycles(dag_raw, totals)
            print(f"  [Server] stage4: final DAG {int(self.dag.sum())} arrows, is_dag {is_dag(self.dag)}")

        return ArrayRecord([np.array([])]), MetricRecord({})

    # -- unused (no evaluation round) -----------------------------------------

    def configure_evaluate(self, server_round, arrays, config, grid):
        return []

    def aggregate_evaluate(self, server_round, replies):
        return None

    def summary(self):
        print(f"FedCSLHDStrategy - {len(self.stages)} rounds: {self.stages}")
