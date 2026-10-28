"""
FedCSL-HD, stage 3: global skeleton from the cluster skeletons.

Paper: Ding et al. 2025, Section II.C.
  Part 1 (boundary points): candidates = variables with >= 2 neighbours in
         the stage 2 skeleton; every client runs HITON-PC on each candidate
         over ALL variables; weighted vote keeps the candidates that have a
         neighbour in another cluster.
  Part 2 (global skeleton): each client adds the HITON-PC neighbours of the
         boundary points to the stage 2 skeleton (only the boundary point's
         row); the server votes per entry (+W / -W, keep if > 0).
  Part 3 (conflict repair): u -> v kept but v -> u not: each client votes
         +W if (PC(u) & PC(v)) & SepSet(u, v) is empty, else -W; keep the
         edge if the total > 0.

Own interpretations (the paper is not specific, document them):
  - "PC(X) and X not in the same cluster": +W if AT LEAST ONE neighbour is
    in another cluster.
  - client global skeleton: stage 2 skeleton + row of each boundary point
    set to 1 for its HITON-PC neighbours (rows only -> asymmetric matrix).
  - PC set of a non-boundary variable in part 3: its neighbours in the
    stage 2 skeleton.
  - SepSet in part 3: HITON-PC sepsets of the client, else its stage 2
    sepsets; no sepset = empty set (edge kept by that client).

Data formats (same as stage 2):
  skeleton: boolean (n_vars, n_vars) matrix
  sepsets:  dict {(x, y): tuple of variables} with x < y
  pc_sets:  dict {variable: list of neighbour variables}
"""

import numpy as np

from fedcsl_hd.aggregate_server import client_weight

from fedcsl.csl.hiton_pc import hiton_pc


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# creation of a lookup table of the clusters --> able to say which variable belongs to which cluster
def cluster_labels(clusters, n_vars):
    """labels[v] = index of the cluster that contains v (same as stage 1 step 9)."""
    labels = [0] * n_vars

    for c in range(len(clusters)):
        for v in clusters[c]:
          labels[v] = c

    return labels

# lists variables that are connected to v in an existent skeleton
def neighbours(skeleton, v):
    """List of the variables connected to v in a (symmetric) skeleton."""

    result = []
    for w in range(len(skeleton)):
      if skeleton[v,w]: # if there is an edge between v and w
          result.append(w)
    
    return result


# ---------------------------------------------------------------------------
# Part 1: boundary points
# ---------------------------------------------------------------------------

# retain every variable with at least 2 neighbours in the stage 2 skeleton --> hiton_pc is used on them
def candidate_nodes(skeleton):
    """Server: impNode = variables with at least 2 neighbours."""
    impNode = []
    for v in range(len(skeleton)):
        if len(neighbours(skeleton, v)) >= 2:
           impNode.append(v)    
    return impNode


# HITON-PC per candidate over all variables: 
# neighbours (to find edges between clusters) + separating sets (for conflict repair in part 3)
def client_pc_sets(data, nodes, n_levels, alpha=0.01, max_k=3):
    """Client: HITON-PC on every node over ALL variables.

    data     : (n_samples, n_vars) integer array of this client
    nodes    : the candidate variables to run HITON-PC on
    n_levels : number of values of each variable (same as in stage 2)

    Returns (pc_sets, sepsets):
      pc_sets: {node: list of neighbours}
      sepsets: {(x, y): tuple} with x < y, for the pairs HITON-PC separated
    """

    pc_sets = {}
    sepsets = {}
    for node in nodes:
        pc, _, node_sepsets = hiton_pc(data, node, n_levels, alpha, max_k, return_sepsets=True)
        pc_sets[node] = pc
        for x in node_sepsets:
            sepsets[(min(node, x), max(node, x))] = node_sepsets[x]
    return pc_sets, sepsets


# keeping the candidates depending on the total
def boundary_points(candidates, all_pc_sets, labels, all_n_samples):
    """Server: weighted vote per candidate (keep if total >= 0).

    Client vote for candidate u: +W if at least one neighbour of u is in
    another cluster than u, else -W.
    """
    kept_candidates = []

    for u in candidates:
      # 1: for each candidate u: total = 0
      total = 0

      # 2:   for each client c: w = client_weight(all_n_samples[c])
      #             outside = any neighbour v in all_pc_sets[c][u] with labels[v] != labels[u]
      #             total += w if outside else -w
      for c in range(len(all_n_samples)):
          w = client_weight(all_n_samples[c])
          outside = False
          for v in all_pc_sets[c][u]:
            if labels[v] != labels[u]:
              outside = True

          if outside:
              total += w
          else:
              total -= w

      # 3:   paper removes u if total < 0 -> keep if total >= 0
      if total >= 0:
        kept_candidates.append(u)

    # 4: return the list of kept candidates
    return kept_candidates


# ---------------------------------------------------------------------------
# Part 2: global skeleton
# ---------------------------------------------------------------------------

# goes through the skeleton to discover any edges that go from one cluster to another cluster
def client_global_skeleton(skeleton, boundary, pc_sets):
    """Client: stage 2 skeleton + rows of the boundary points.

    Returns a boolean matrix that may be asymmetric.
    """
    # 1: copy the stage 2 skeleton (skeleton.copy(), never change the input)
    skeleton_copy = skeleton.copy()

    # 2: for each u in boundary: for each v in pc_sets[u]: set [u, v] = True
    for u in boundary:
       for v in pc_sets[u]:
          skeleton_copy[u,v] = True

    return skeleton_copy


# Weighted vote per pair of variables: each client adds +w (has the edge) or -w (doesn't), 
# summed over all clients in totals.
def vote_matrix(all_skeletons, all_n_samples):
    """Server: per entry +W if the client has it, -W if not; returns the totals."""
    # 1: totals = zeros (n_vars, n_vars)
    n_vars = all_skeletons[0].shape[0]
    totals = np.zeros((n_vars, n_vars))

    # 2: for each client c: w = client_weight(...);
    #         double loop u, v (skip u == v): totals[u, v] += w or -w
    for c in range(len(all_n_samples)):
      w = client_weight(all_n_samples[c])
      for u in range(n_vars):
         for v in range(n_vars):
            if u == v:
               continue
            if all_skeletons[c][u,v]:
              totals[u,v] += w
            else:
              totals[u,v] -= w
         
    return totals


# ---------------------------------------------------------------------------
# Part 3: conflict repair
# ---------------------------------------------------------------------------

# Client vote on a conflicting edge u-v: 
# against (False) if a shared neighbour of u and v is in their separating set, i.e. the link goes through it, 
# otherwise for (True)
def client_conflict_vote(u, v, pc_u, pc_v, sepsets):
    """Client: True (+W) if (PC(u) & PC(v)) & SepSet(u, v) is empty."""
    # 1: common = variables in both pc_u and pc_v
    common = []
    for x in pc_u:
       if x in pc_v:
          common.append(x)

    # 2: sepset = sepsets.get((min(u, v), max(u, v)), ())   (no sepset -> empty)
    sepset = sepsets.get((min(u, v), max(u, v)), ()) 

    # 3: return True if no variable of common is in sepset
    for x in common:
        if x in sepset:
            return False   # shared neighbour separates u and v -> vote against
    return True            # nothing shared -> vote for the edge


# Builds the final global skeleton: keeps edges both directions agree on, 
# and settles one-sided (conflicting) edges with a weighted client vote.
def repair_conflicts(totals, skeleton, boundary, all_pc_sets, all_sepsets, all_n_samples):
    """Server + clients: build the final symmetric global skeleton.

    For each pair u < v:
      both totals > 0       -> edge
      both totals <= 0      -> no edge
      exactly one > 0       -> conflict: weighted vote with client_conflict_vote
    PC set of u for client c: all_pc_sets[c][u] if u is a boundary point,
    else neighbours(skeleton, u).
    """
    # 1: empty final skeleton
    n_vars = skeleton.shape[0]
    final = np.zeros((n_vars, n_vars), dtype=bool)

    # 2: check every pair once (u < v)
    for u in range(n_vars):
        for v in range(u + 1, n_vars):
            uv_kept = totals[u, v] > 0
            vu_kept = totals[v, u] > 0

            if uv_kept and vu_kept:
                # both directions agree: edge
                final[u, v] = True
                final[v, u] = True

            elif uv_kept or vu_kept:
                # 3: conflict (only one direction kept): weighted client vote
                total = 0
                for c in range(len(all_n_samples)):
                    w = client_weight(all_n_samples[c])

                    if u in boundary:
                        pc_u = all_pc_sets[c][u]
                    else:
                        pc_u = neighbours(skeleton, u)
                    if v in boundary:
                        pc_v = all_pc_sets[c][v]
                    else:
                        pc_v = neighbours(skeleton, v)

                    if client_conflict_vote(u, v, pc_u, pc_v, all_sepsets[c]):
                        total += w
                    else:
                        total -= w

                if total > 0:
                    final[u, v] = True
                    final[v, u] = True
            # else: both directions rejected -> no edge (final stays False)

    # 4: return the final symmetric skeleton
    return final


# ---------------------------------------------------------------------------
# Offline simulation (no Flower), like run_stage2
# ---------------------------------------------------------------------------

# Runs stage 3 in-process: candidates, client HITON-PC, boundary vote, global skeleton vote, conflict repair.
def run_stage3(client_data, clusters, skeleton, stage2_sepsets, alpha=0.01, max_k=3):
    """client_data:    list of arrays (n_samples, n_vars), one per client
    clusters:       output of stage 1
    skeleton:       stage 2 skeleton (output of run_stage2)
    stage2_sepsets: stage 2 sepsets per client (output of run_stage2)
    """
    n_vars = skeleton.shape[0]
    n_levels = [d.max(axis=0) + 1 for d in client_data]   # per client, like stage 2
    
    # 1: server: candidates and cluster labels
    candidates = candidate_nodes(skeleton)
    labels = cluster_labels(clusters, n_vars)

    # 2: clients: HITON-PC on the candidates
    #    merge sepsets per client: stage 2 sepsets, overwritten by HITON-PC sepsets
    all_pc_sets = []
    all_sepsets = []
    all_n_samples = []
    for c in range(len(client_data)):
        data = client_data[c]
        pc_sets, hiton_sepsets = client_pc_sets(data, candidates, n_levels[c], alpha, max_k)

        merged = dict(stage2_sepsets[c])   # copy, never change the input
        for pair in hiton_sepsets:
            merged[pair] = hiton_sepsets[pair]

        all_pc_sets.append(pc_sets)
        all_sepsets.append(merged)
        all_n_samples.append(data.shape[0])

    # 3: server: boundary points (part 1)
    boundary = boundary_points(candidates, all_pc_sets, labels, all_n_samples)

    # 4: clients: global skeletons; server: vote per entry (part 2)
    all_skeletons = []
    for c in range(len(client_data)):
        all_skeletons.append(client_global_skeleton(skeleton, boundary, all_pc_sets[c]))
    totals = vote_matrix(all_skeletons, all_n_samples)

    # 5: repair conflicts -> final global skeleton (part 3)
    return repair_conflicts(totals, skeleton, boundary, all_pc_sets, all_sepsets, all_n_samples)
