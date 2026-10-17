"""FedCSL-HD stage 2: iterative skeleton learning per cluster (offline simulation).

Paper, section II.B. All clients share the same clusters (from stage 1).
  * Start: every cluster is a complete graph; no edges between clusters.
  * For level l = 0, 1, ..., max_sx:
        Step 1 (clients): each client prunes the current skeleton with one PC
                level on its own data, and keeps its separating sets.
        Step 2 (server):  weighted vote over the clients' skeletons (Eq. 2);
                the result is every client's starting skeleton for level l + 1.
  * Output: the final merged skeleton and each client's separating sets.

This runs everything in one process (no Flower). In the Flower version each
level becomes one round: clients do step 1, the server does step 2.

"max_sx (is 3)" in the paper is ambiguous (levels 0..3 or 1..3), so it is a
parameter: levels 0, 1, ..., max_sx are run.
"""
import numpy as np

from fedcsl_hd.aggregate_server import client_weight, merge_skeletons
from fedcsl_hd.pc import pc_level


def cluster_start_skeleton(clusters, n_vars):
    """Complete graph inside each cluster, no edges between clusters.

    Args:
        clusters: list of lists of variable indices, e.g. [[0, 1, 4], [2, 3]].
        n_vars: total number of variables.
    """
    skeleton = np.zeros((n_vars, n_vars), dtype=bool)
    for cluster in clusters:
        for x in cluster:
            for y in cluster:
                if x != y:
                    skeleton[x, y] = True
    return skeleton


def run_stage2(client_data, clusters, alpha=0.01, max_sx=3):
    """Stage 2 for all clients, simulated in one process.

    Args:
        client_data: list of (n_samples_c, n_vars) int arrays, one per client, 0-based.
        clusters: list of lists of variable indices (the unified clusters from stage 1).
        alpha: significance level of the G² tests.
        max_sx: last PC level that is run.

    Returns:
        (skeleton, sepsets_per_client):
          skeleton: (n_vars, n_vars) bool array, the final merged skeleton (skelF)
          sepsets_per_client: list (one per client) of {(x, y): tuple} dicts
    """
    n_vars = client_data[0].shape[1]
    weights = [client_weight(len(d)) for d in client_data]
    n_levels = [d.max(axis=0) + 1 for d in client_data]       # per client, like FedCSL

    skeleton = cluster_start_skeleton(clusters, n_vars)
    sepsets_per_client = [{} for _ in client_data]

    # For level = 0, 1, ..., max_sx:
    #   1. (clients) for each client c:
    #          its_skeleton, sepsets_per_client[c] = pc_level(client_data[c], skeleton, level,
    #                                                         n_levels[c], alpha, sepsets_per_client[c])
    #      collect the clients' skeletons in a list

    for level in range(0, max_sx+1):
        clients_skeletons = []
        for c in range(len(client_data)):
            client_skel, sepsets_per_client[c] = pc_level(client_data[c], skeleton, level,
                                                        n_levels[c], alpha, sepsets_per_client[c])
            clients_skeletons.append(client_skel)

        #2. (server) skeleton = merge_skeletons(list of client skeletons, weights)
        skeleton = merge_skeletons(clients_skeletons, weights)

    return skeleton, sepsets_per_client
