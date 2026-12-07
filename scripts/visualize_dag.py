"""scripts/visualize_dag.py — visualise a FedCSL recovered DAG.

Adapted from FedDAG's ``scripts/visualize_W.py`` but for a **binary** DAG
(FedCSL outputs a 0/1 adjacency, not weighted logits — there is no threshold,
no temperature and no weight histogram).

Usage:

    # by model id (reads models/<machine>/dag_<id>.npy + test_<id>.npy,
    # and dataset/labels from results/<machine>/results.csv)
    python scripts/visualize_dag.py --id 1

    # by explicit paths
    python scripts/visualize_dag.py --dag dag_final.npy --test test.npy --dataset child

Panels: estimated-DAG heatmap, estimated graph, estimated-vs-truth comparison
(TP/FP/FN), true-DAG heatmap, true graph, and a metrics table (MetricsDAG —
the same metric used by FedDAG).
"""

import argparse
import csv
import os
import sys

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import networkx as nx
from matplotlib.lines import Line2D

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, _ROOT)

from fedcsl.datasets import BENCHMARKS, get_benchmark_node_names, get_true_dag
from fedcsl.evaluation import MetricsDAG
from fedcsl.metrics import is_dag as is_dag_matrix


# ── CSV lookup (optional, only with --id) ────────────────────────────────────
def _results_row(model_id: int, machine: str) -> dict | None:
    path = os.path.join(_ROOT, "results", machine, "results.csv")
    if not os.path.exists(path):
        return None
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                if int(row.get("model_id", "") or -1) == model_id:
                    return dict(row)
            except ValueError:
                pass
    return None


# ── layout / drawing helpers ─────────────────────────────────────────────────
def _make_layout(d: int, seed: int = 0):
    G_full = nx.complete_graph(d, create_using=nx.Graph())
    return nx.spring_layout(G_full, seed=seed, k=2.5 / max(d ** 0.5, 1), iterations=80)


def _node_kwargs(d: int, node_labels):
    node_sz = 600 if not node_labels else max(400, 600 + 40 * (max(len(str(l)) for l in node_labels) - 2))
    font_sz = 9 if not node_labels else max(5, 9 - max(len(str(l)) for l in node_labels) // 3)
    return node_sz, font_sz


def draw_graph(ax, adj, title, pos, node_labels=None, color="#2ecc71"):
    d = adj.shape[0]
    G = nx.DiGraph(); G.add_nodes_from(range(d))
    edges = [(i, j) for i in range(d) for j in range(d) if adj[i, j] != 0]
    G.add_edges_from(edges)
    ax.set_facecolor("#f8f9fa")
    node_sz, font_sz = _node_kwargs(d, node_labels)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#4C72B0", node_size=node_sz, alpha=0.9)
    labels = {i: node_labels[i] for i in range(d)} if node_labels else None
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_color="white",
                            font_size=font_sz, font_weight="bold")
    if edges:
        nx.draw_networkx_edges(G, pos, edgelist=edges, ax=ax, edge_color=color,
                               arrowsize=18, width=1.8, connectionstyle="arc3,rad=0.1")
    ax.set_title(f"{title}\n{d} nodes · {len(edges)} edges", fontsize=10)
    ax.axis("off")


def draw_comparison_graph(ax, B_est, B_true, title, pos, node_labels=None):
    est  = (np.abs(B_est)  > 0).astype(int)
    true = (np.abs(B_true) > 0).astype(int)
    d = est.shape[0]
    G = nx.DiGraph(); G.add_nodes_from(range(d))
    tp, fp, fn = [], [], []
    for i in range(d):
        for j in range(d):
            if est[i, j] and true[i, j]:
                tp.append((i, j)); G.add_edge(i, j)
            elif est[i, j] and not true[i, j]:
                fp.append((i, j)); G.add_edge(i, j)
            elif not est[i, j] and true[i, j]:
                fn.append((i, j)); G.add_edge(i, j)
    ax.set_facecolor("#f8f9fa")
    node_sz, font_sz = _node_kwargs(d, node_labels)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#4C72B0", node_size=node_sz, alpha=0.9)
    labels = {i: node_labels[i] for i in range(d)} if node_labels else None
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_color="white",
                            font_size=font_sz, font_weight="bold")
    kw = dict(arrowsize=18, width=2.2, connectionstyle="arc3,rad=0.1")
    if tp: nx.draw_networkx_edges(G, pos, edgelist=tp, ax=ax, edge_color="#2ecc71", **kw)
    if fp: nx.draw_networkx_edges(G, pos, edgelist=fp, ax=ax, edge_color="#e74c3c", **kw)
    if fn: nx.draw_networkx_edges(G, pos, edgelist=fn, ax=ax, edge_color="#e67e22", style="dashed", **kw)
    legend = [
        Line2D([0], [0], color="#2ecc71", lw=2, label=f"TP ({len(tp)})"),
        Line2D([0], [0], color="#e74c3c", lw=2, label=f"FP ({len(fp)})"),
        Line2D([0], [0], color="#e67e22", lw=2, ls="--", label=f"FN ({len(fn)})"),
    ]
    ax.legend(handles=legend, loc="upper right", fontsize=8, framealpha=0.85)
    ax.set_title(f"{title}\nTP={len(tp)} · FP={len(fp)} · FN={len(fn)}", fontsize=10)
    ax.axis("off")


def draw_heatmap(ax, matrix, title, node_labels=None, cmap="Greens"):
    d = matrix.shape[0]
    im = ax.imshow(matrix, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    im.format_cursor_data = lambda data: ""
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("node j (child)", fontsize=8)
    ax.set_ylabel("node i (parent)", fontsize=8)
    ticks = list(range(d))
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    fsz = max(5, 8 - d // 5)
    if node_labels:
        ax.set_xticklabels(node_labels, fontsize=fsz, rotation=45, ha="right")
        ax.set_yticklabels(node_labels, fontsize=fsz)
    else:
        ax.set_xticklabels([str(t) for t in ticks], fontsize=fsz)
        ax.set_yticklabels([str(t) for t in ticks], fontsize=fsz)


def main():
    p = argparse.ArgumentParser(description="Visualise a FedCSL recovered DAG.")
    p.add_argument("--id", type=int, default=None, help="model_id (loads models/<machine>/dag_<id>.npy)")
    p.add_argument("--machine", default="PC", help="sub-folder under models/ and results/")
    p.add_argument("--dag", default="dag_final.npy", help="path to the estimated DAG .npy (ignored with --id)")
    p.add_argument("--test", default="test.npy", help="path to B_true .npy (ignored with --id)")
    p.add_argument("--dataset", default=None, help="dataset name (for node labels): child|sachs|alarm|simulation")
    args = p.parse_args()

    dataset = args.dataset
    if args.id is not None:
        mdir = os.path.join(_ROOT, "models", args.machine)
        dag_path  = os.path.join(mdir, f"dag_{args.id:04d}.npy")
        test_path = os.path.join(mdir, f"test_{args.id:04d}.npy")
        save_path = os.path.join(mdir, f"visualization_{args.id:04d}.png")
        row = _results_row(args.id, args.machine)
        if row and dataset is None:
            dataset = row.get("dataset")
    else:
        dag_path, test_path = args.dag, args.test
        save_path = "dag_visualization.png"

    if not os.path.exists(dag_path):
        print(f"[ERROR] DAG file not found: {dag_path}")
        sys.exit(1)

    dag = np.load(dag_path).astype(float)
    d = dag.shape[0]
    B_est = (np.abs(dag) > 0).astype(float)

    if os.path.exists(test_path):
        B_true = np.load(test_path).astype(float)
    elif dataset:
        B_true = get_true_dag({"dataset": dataset, "num-nodes": d}).astype(float)
    else:
        print(f"[ERROR] B_true not found ({test_path}) and no --dataset to regenerate it.")
        sys.exit(1)

    m = MetricsDAG(B_est.copy(), B_true.copy()).metrics
    is_dag = is_dag_matrix(B_est)

    print("\n" + "=" * 40)
    print(f"is_dag  : {'YES' if is_dag else 'NO'}")
    print(f"SHD     : {m['shd']}   (lower better)")
    print(f"F1      : {m['F1']:.4f}")
    print(f"TPR     : {m['tpr']:.3f}   FDR: {m['fdr']:.3f}   G-score: {m['gscore']:.3f}")
    print("=" * 40 + "\n")

    dataset_key = (dataset or "").lower()
    node_labels = get_benchmark_node_names(dataset_key) if dataset_key in BENCHMARKS else None
    if node_labels and len(node_labels) != d:
        node_labels = None

    fig = plt.figure(figsize=(19, 11))
    fig.suptitle(f"FedCSL · {dataset or 'DAG'} · {d} nodes", fontsize=13, fontweight="bold", y=0.98)
    gs = gridspec.GridSpec(2, 3, figure=fig, height_ratios=[1, 1],
                           width_ratios=[1, 1, 1.2], hspace=0.32, wspace=0.28)

    pos = _make_layout(d)
    ax_hm_e = fig.add_subplot(gs[0, 0]); draw_heatmap(ax_hm_e, B_est, "Estimated DAG (binary)", node_labels)
    ax_g_e  = fig.add_subplot(gs[0, 1]); draw_graph(ax_g_e, B_est, "Estimated graph", pos, node_labels)
    ax_cmp  = fig.add_subplot(gs[:, 2]); draw_comparison_graph(ax_cmp, B_est, B_true, "Estimated vs. Ground Truth", pos, node_labels)
    ax_hm_t = fig.add_subplot(gs[1, 0]); draw_heatmap(ax_hm_t, (np.abs(B_true) > 0).astype(float), "True DAG (B_true)", node_labels, cmap="Purples")
    ax_g_t  = fig.add_subplot(gs[1, 1]); draw_graph(ax_g_t, B_true, "True graph", pos, node_labels, color="#8e44ad")

    # metrics table over the estimated-graph cell's spare space
    txt = (f"is_dag        {'YES' if is_dag else 'NO'}\n"
           f"SHD           {m['shd']}\n"
           f"F1            {m['F1']:.4f}\n"
           f"TPR           {m['tpr']:.3f}\n"
           f"FDR           {m['fdr']:.3f}\n"
           f"FPR           {m['fpr']:.3f}\n"
           f"Precision     {m['precision']:.3f}\n"
           f"Recall        {m['recall']:.3f}\n"
           f"G-score       {m['gscore']:.3f}\n"
           f"edges pred    {int(m['nnz'])}\n"
           f"edges true    {int(np.sum(np.abs(B_true) > 0))}")
    ax_cmp.text(1.02, 0.5, txt, transform=ax_cmp.transAxes, fontsize=10, va="center",
                family="monospace", bbox=dict(boxstyle="round", fc="#f7f7f7", ec="#ccc"))

    plt.savefig(save_path, dpi=150, bbox_inches="tight", pad_inches=0.2, facecolor="white")
    print(f"[INFO] Figure saved -> {save_path}")
    try:
        plt.show()
    except Exception:
        pass


if __name__ == "__main__":
    main()
