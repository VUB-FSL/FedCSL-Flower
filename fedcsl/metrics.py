"""fedag/metrics.py: Evaluation metrics for causal DAG recovery."""

from scipy.linalg import expm as scipy_expm
import networkx as nx
import numpy as np


def threshold_W(W: np.ndarray, threshold: float = 0.05) -> np.ndarray:
    """Threshold W to a binary adjacency matrix.

    Args:
        W: (d, d) estimated weight matrix.
        threshold: Edges with |W[i,j]| >= threshold are kept.

    Returns:
        B_est: (d, d) binary adjacency matrix.
    """
    return (np.abs(W) >= threshold).astype(float)


def is_dag(W: np.ndarray, threshold: float = 0.05, h_tol: float = 1e-5) -> bool:
    """Return True iff the thresholded directed graph is acyclic (exact O(V + E) check)."""
    B = threshold_W(W, threshold)
    G = nx.from_numpy_array(B != 0, create_using=nx.DiGraph)
    return bool(nx.is_directed_acyclic_graph(G))


def compute_h(W: np.ndarray, square: bool = True) -> float:
    """NOTEARS acyclicity value with diagonal zeroed.

    square=True  → h = trace(expm(W∘W)) - d   (linear NOTEARS: W has signs,
                   squaring guarantees non-negative entries).
    square=False → h = trace(expm(W)) - d     (paper Eq. 6 for the nonlinear
                   strategies: W is already a soft adjacency in [0,1]).

    Both are 0 iff the (thresholded) graph is acyclic.
    """
    W64 = np.asarray(W, dtype=np.float64)
    d = W64.shape[0]
    mask = 1.0 - np.eye(d, dtype=np.float64)
    Wm = W64 * mask
    A = Wm * Wm if square else Wm
    return float(np.trace(scipy_expm(A)) - d)


def prune_to_dag(W_adj: np.ndarray, B_est: np.ndarray) -> tuple:
    """Iteratively cut the weakest predicted edge until B_est is a DAG.

    Implements the paper's thresholding post-processing (Sec. 4.3): if the
    thresholded graph still has cycles, remove one-by-one the edge with the
    minimum |W_adj| value until the graph is acyclic.

    Args:
        W_adj: (d, d) continuous adjacency (weights or probabilities) used to
            rank edge strength.
        B_est: (d, d) binary adjacency after thresholding.

    Returns:
        (B_pruned, n_cut): the acyclic binary adjacency and how many edges
        were removed. n_cut > 0 in the final report is a signal that the
        acyclicity constraint had not fully converged.
    """
    import networkx as nx

    B = B_est.copy().astype(float)
    n_cut = 0
    while True:
        G = nx.from_numpy_array(B, create_using=nx.DiGraph)
        if nx.is_directed_acyclic_graph(G):
            break
        # Candidates: only edges inside a cycle (both endpoints in the same
        # strongly connected component of size >= 2). The paper cuts the global
        # minimum edge; restricting to cycle edges is the same rule applied
        # only where it can break a cycle, so no acyclic-part edge is lost.
        scc_id: dict = {}
        scc_size: dict = {}
        for k, comp in enumerate(nx.strongly_connected_components(G)):
            for node in comp:
                scc_id[node] = k
            scc_size[k] = len(comp)
        candidates = [
            (i, j) for i, j in np.argwhere(B == 1)
            if scc_id[int(i)] == scc_id[int(j)] and scc_size[scc_id[int(i)]] >= 2
        ]
        i, j = min(candidates, key=lambda e: abs(W_adj[e[0], e[1]]))
        B[i, j] = 0
        n_cut += 1
    return B, n_cut