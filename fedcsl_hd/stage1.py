"""
FedCSL-HD, stage 1: federated unified clusters.

Paper: Ding et al. 2025, Section II.A.
  Step 1 (client): cluster the variables with PEF's modified hierarchical
                   clustering (Gu & Zhou 2020, Section 3.1, Algorithm 1).
  Step 2 (server): combine the client clusterings with the weight matrix
                   of Eq. 1 and build the unified clusters.

The clustering on the client is pluggable: any function
    cluster_fn(data) -> labels
works, where labels[v] is the cluster id of variable v.

Output format: a list of clusters, each a list of variable indices,
e.g. [[0, 1, 4], [2, 3]]
"""

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform

from fedcsl_hd.aggregate_server import client_weight

from sklearn.metrics import normalized_mutual_info_score


# ---------------------------------------------------------------------------
# Distance between variables (client side)
# ---------------------------------------------------------------------------

def correlation_distance(data):
    """PEF Eq. 4: d(i, j) = 1 - |corr(x_i, x_j)|. Meant for Gaussian data.

    data: array (n_samples, n_vars). Returns a (n_vars, n_vars) matrix.
    """
    #1: compute the correlation matrix between columns (np.corrcoef, data.T)
    corr_matrix = np.corrcoef(data.T)

    #2: a constant column gives NaN correlation -> replace NaN by 0
    corr_matrix = np.nan_to_num(corr_matrix, nan=0.0)

    #3: distance = 1 - |corr|, diagonal 0
    dist_matrix = 1 - np.abs(corr_matrix)
    np.fill_diagonal(dist_matrix, 0)

    return dist_matrix


def mutual_info_distance(data):

    """Discrete alternative (not in the paper): d(i, j) = 1 - NMI(x_i, x_j).

    PEF says discrete data needs "a suitable similarity measure" but does
    not choose one
    """
    n_vars = data.shape[1]

    # 1: create an (n_vars, n_vars) matrix of zeros
    matrix = np.zeros((n_vars, n_vars))

    # 2: for each pair i < j, distance = 1 - NMI (matrix is symmetric)
    for i in range(n_vars):
        for j in range(i+1, n_vars):
            nmi = normalized_mutual_info_score(data[:, i], data[:, j])
            matrix[i, j] = 1 - nmi
            matrix[j, i] = 1 - nmi

    # 3: return the matrix (diagonal stays 0)
    return matrix

def fast_mutual_info_distance(data):
    """Same result as mutual_info_distance (d = 1 - NMI, sklearn's default
    "arithmetic" normalisation), but much faster: sklearn checks its input and
    builds a table on every call, here the per-variable work is done once and
    each pair only needs one np.bincount.

    data: int array (n_samples, n_vars) with codes >= 0.
    """
    n_samples, n_vars = data.shape
    log_n = np.log(n_samples)

    # 1: per variable, once: counts per category, entropy, number of distinct values
    counts = []      # counts[v][c] = how often variable v has value c
    entropy = []     # entropy of variable v (natural log, like sklearn)
    n_distinct = []  # number of values that actually occur
    for v in range(n_vars):
        c = np.bincount(data[:, v])
        counts.append(c)
        nz = c[c > 0].astype(np.float64)
        n_distinct.append(len(nz))
        # same formula as sklearn's entropy(): -sum(p * (log(count) - log(n)))
        entropy.append(-np.sum((nz / n_samples) * (np.log(nz) - log_n)))

    # 2: every pair i < j
    matrix = np.zeros((n_vars, n_vars))
    for i in range(n_vars):
        for j in range(i + 1, n_vars):
            # special case in sklearn: both variables constant -> NMI = 1
            if n_distinct[i] == 1 and n_distinct[j] == 1:
                nmi = 1.0
            # special case in sklearn: only one of them constant -> MI = 0 -> NMI = 0
            elif n_distinct[i] == 1 or n_distinct[j] == 1:
                nmi = 0.0
            else:
                # joint counts: one code per (value of i, value of j)
                n_cat_j = len(counts[j])
                joint = np.bincount(data[:, i] * n_cat_j + data[:, j])
                cells = np.nonzero(joint)[0]          # cells that occur
                n_ij = joint[cells].astype(np.float64)
                a = cells // n_cat_j                  # value of i in each cell
                b = cells % n_cat_j                   # value of j in each cell

                # mutual information, same formula and order as sklearn's mutual_info_score
                p_ij = n_ij / n_samples
                outer = counts[i][a].astype(np.int64) * counts[j][b].astype(np.int64)
                log_outer = -np.log(outer) + log_n + log_n
                mi = p_ij * (np.log(n_ij) - log_n) + p_ij * log_outer
                mi = np.where(np.abs(mi) < np.finfo(mi.dtype).eps, 0.0, mi)
                mi = max(mi.sum(), 0.0)

                # sklearn: mi == 0 -> NMI = 0; otherwise divide by the mean entropy
                if mi == 0:
                    nmi = 0.0
                else:
                    nmi = mi / ((entropy[i] + entropy[j]) / 2)

            matrix[i, j] = 1 - nmi
            matrix[j, i] = 1 - nmi

    # diagonal stays 0
    return matrix


# ---------------------------------------------------------------------------
# PEF modified hierarchical clustering (client side), Algorithm 1
# ---------------------------------------------------------------------------

def single_link_distance(cluster_a, cluster_b, D):
    """Smallest distance between a variable of cluster_a and one of cluster_b."""
    best = float("inf")
    for a in cluster_a:
        for b in cluster_b:
            if D[a, b] < best:
                best = D[a, b]
    return best

def pef_cluster(data, distance_fn=fast_mutual_info_distance, k_max=20):
    """Return labels: list of length n_vars, labels[v] = cluster id (0..k-1)."""
    n_vars = data.shape[1]

    # 1: distance matrix D (n_vars x n_vars)
    D = distance_fn(data)

    # 2: average-linkage hierarchical clustering
    # scipy wants the condensed form: squareform(D, checks=False)
    # Z has n_vars - 1 rows; row h merges clusters Z[h, 0] and Z[h, 1]
    # into a new cluster with id n_vars + h
    Z = linkage(squareform(D, checks=False), method="average")

    # 3: replay the merges level by level.
    # Level 0 = every variable alone. Level h = after h merges.
    # Keep a dict  cluster_id -> list of variables  and, at every level,
    # store a copy of the current clusters (list of lists).
    current = {}
    for v in range(n_vars):
        current[v] = [v]

    levels = []
    levels.append(list(current.values())) # level 0: all singletons

    for h in range(n_vars - 1):
        a = int(Z[h, 0])
        b = int(Z[h, 1])
        current[n_vars + h] = current[a] + current[b] # new merged cluster
        del current[a]
        del current[b]
        levels.append(list(current.values())) # level h + 1


    # 4: count the big clusters (>= 5% of the variables) at each level
    min_size = 0.05 * n_vars

    big_counts = []
    for level in levels:
        count = 0
        for cluster in level:
            if len(cluster) >= min_size:
                count += 1
        big_counts.append(count)

    # 5: k = most big clusters at any level, capped at k_max (Eq. 5)
    k = min(k_max, max(big_counts))  

    # 6: ell = highest level that still has k big clusters (Eq. 6)
    ell = 0
    for h in range(len(levels)):
        if big_counts[h] == k:
            ell = h

    # 7: sort the clusters at level ell from largest to smallest; the first k are the big ones
    clusters = sorted(levels[ell], key=len, reverse=True)

    # 8: merge each small cluster into its closest cluster (single linkage) until only k remain
    while len(clusters) > k:
        best_dist = float("inf")
        best_i = None
        best_j = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if j < k:
                    continue #never merge two big clusters
                distance = single_link_distance(clusters[i], clusters[j], D)
                if distance < best_dist:
                    best_dist = distance
                    best_i = i
                    best_j = j

        clusters[best_i] = clusters[best_i] + clusters[best_j]
        del clusters[best_j]

    # 9: labels[v] = index of the cluster that contains variable v
    labels = [0] * n_vars
    for cluster_id in range(len(clusters)):
        for v in clusters[cluster_id]:
            labels[v] = cluster_id
    return labels
    


# ---------------------------------------------------------------------------
# Server side: Eq. 1 and unified clusters
# ---------------------------------------------------------------------------

def weight_matrix(labels, n_samples):
    """Eq. 1 for one client.

    WM[u, v] = +W if u and v are in the same cluster,
               -W if they are in different clusters,
                0 on the diagonal,
    with W = log(n_samples) (client_weight).
    """
    # 1: client weight W = log(n_samples)
    w = client_weight(n_samples)

    # 2: +w if same cluster, -w if not, 0 on the diagonal
    n_vars = len(labels)
    result_matrix = np.zeros((n_vars, n_vars))
    for u in range(n_vars):
        for v in range(n_vars):
            if u == v:
                continue # diagonal stays 0
            if labels[u] == labels[v]:
                result_matrix[u, v] = w
            else:
                result_matrix[u, v] = -w

    return result_matrix



def unified_clusters(all_labels, all_n_samples):
    """Sum the client weight matrices and build the unified clusters.

    all_labels:    one labels list per client
    all_n_samples: one sample count per client (same order)
    """
    n_vars = len(all_labels[0])
    # 1: sum of all clients' weight matrices (weighted vote per pair of variables)

    result_matrix = np.zeros((n_vars, n_vars))
    for c in range(len(all_labels)):
        result_matrix = result_matrix + weight_matrix(all_labels[c], all_n_samples[c])

    # 2: greedy grouping (own interprestation, paper not specific):
    #    for each unassigned u (in order), new cluster = u + every
    #    unassigned v with result_matrix[u, v] > 0
    assigned = [False] * n_vars
    clusters = []
    for u in range(n_vars):
        if assigned[u]:
            continue
        new_cluster = [u]
        assigned[u] = True
        for v in range(n_vars):
            if not assigned[v] and result_matrix[u, v] > 0:
                new_cluster.append(v)
                assigned[v] = True
        clusters.append(new_cluster)

    # 3: return list of clusters (list of lists of variable indices)
    return clusters


# ---------------------------------------------------------------------------
# Offline simulation (no Flower), like run_stage2
# ---------------------------------------------------------------------------

def run_stage1(client_data, cluster_fn=pef_cluster, clustering="auto", min_vars=25):
    """client_data: list of arrays (n_samples, n_vars), one per client.
    clustering: "auto" (no clustering up to min_vars variables, PEF above),
                "pef" (always PEF) or "none" (one group with all variables).
    """
    n_vars = client_data[0].shape[1]

    # 0: choose the mode; "auto" clusters only big graphs
    if clustering == "auto":
        if n_vars <= min_vars:
            clustering = "none"
        else:
            clustering = "pef"

    # no clustering -> one group with all variables
    if clustering == "none":
        return [list(range(n_vars))]
    
    # 1: each client clusters its own variables and reports its sample count
    all_labels = []
    all_n_samples = []
    for data in client_data:
        all_labels.append(cluster_fn(data))
        all_n_samples.append(data.shape[0])

    # 2: the server combines the clusterings into unified clusters (Eq. 1)
    return unified_clusters(all_labels, all_n_samples)
