"""
FedCSL-HD, stage 4: orientation of the global skeleton.

Paper: Ding et al. 2025, Section II.D.
  Clients: each client orients the global skeleton with greedy hill climbing
           (BDeu score) on its own data -> one DAG per client.
  Server:  weighted vote per direction: G(u, v) = sum over clients of +W if
           the client has u -> v, else -W. Edge u - v becomes u -> v if
           G(u, v) > G(v, u), otherwise v -> u.

Design decisions where the paper is underspecified:
  - only pairs that are edges in the global skeleton are oriented;
  - an edge is kept only if at least one direction has a total > 0
    (otherwise no client kept it after hill climbing);
  - cycles created by the vote are not repaired, only detected (is_dag).

Matrix format: dag[u, v] = 1 means u -> v (same as FedCSL round 2).
"""

import networkx as nx
import numpy as np

from fedcsl.csl.hill_climb import hill_climb
from fedcsl_hd.aggregate_server import client_weight
from fedcsl_hd.stage3 import vote_matrix


# ---------------------------------------------------------------------------
# Client side
# ---------------------------------------------------------------------------

# Each client orients the global skeleton on its own data (same call as FedCSL round 2).
def client_orient(data, skeleton):
    """Return this client's DAG as a boolean (n_vars, n_vars) matrix."""
    client_dag  = hill_climb(data, skeleton)

    return np.array(client_dag , dtype=bool)


# ---------------------------------------------------------------------------
# Server side
# ---------------------------------------------------------------------------

# Server: for every skeleton edge, keep the direction with the higher weighted vote.
def orient_edges(totals, skeleton, total_weight=None):
    """Final DAG from the vote totals (totals[u, v] = vote for u -> v).

    Because every client returns an acyclic DAG, vote_matrix satisfies:
        totals[u, v] + totals[v, u] = -2 * sum(W_c for clients that dropped (u, v)) <= 0.
    When ``total_weight`` (= sum of all client weights) is given, an edge is
    dropped iff NO client kept it (totals[u, v] + totals[v, u] <= -2 * total_weight).
    """

    n_vars = skeleton.shape[0]
    final = np.zeros((n_vars, n_vars), dtype=bool)

    # 2: per skeleton edge: drop if no client kept it, else keep the direction with more votes
    for u in range(n_vars):
      for v in range(u+1, n_vars):
          if skeleton[u,v]:
            if total_weight is not None:
                if totals[u, v] + totals[v, u] <= -2.0 * float(total_weight) + 1e-9:
                    continue                 # no client kept this edge
            elif totals[u, v] < 0 and totals[v, u] < 0:
                continue                     # fallback when total_weight is not passed

            if totals[u, v] > totals[v, u]:
                final[u, v] = True       # orient as u -> v (higher weighted vote)
            else:
                final[v, u] = True       # orient as v -> u (higher vote or tie)

    return final


def break_cycles(adjacency, totals):
    """Break any Condorcet cycles by removing the weakest-voted edge in each cycle."""
    dag = np.asarray(adjacency, dtype=bool).copy()
    while True:
        g = nx.DiGraph(dag.astype(np.int8))
        try:
            cycle = next(nx.simple_cycles(g))
        except StopIteration:
            break
        cycle_edges = list(zip(cycle, cycle[1:] + [cycle[0]]))
        weakest = min(cycle_edges, key=lambda e: (float(totals[e[0], e[1]]), e[0], e[1]))
        dag[weakest[0], weakest[1]] = False
    return dag


def is_dag(adjacency):
    """True if the directed graph has no cycle.

    Repeatedly remove a node without incoming edges; if at some point every
    remaining node has an incoming edge, there is a cycle.
    """
    # 1: remaining = list of all nodes
    remaining = list(range(adjacency.shape[0]))
    # 2: while remaining is not empty:
    #           find a node v in remaining with no edge u -> v from another u in remaining
    #           if there is none: return False (cycle)
    #           remove v from remaining
    while remaining:
      removed_one = False
      for v in remaining:
        incoming_flag = False

        for u in remaining:
        
          if adjacency[u,v] == True:
              incoming_flag = True
              break

        if incoming_flag == False:
          remaining.remove(v)
          removed_one = True
          break

      if removed_one == False:
         return False
    return True



# ---------------------------------------------------------------------------
# Offline simulation (no Flower), like run_stage2 / run_stage3
# ---------------------------------------------------------------------------

# Runs stage 4 in-process: every client orients, the server votes per direction.
def run_stage4(client_data, global_skeleton):
    """client_data:     list of arrays (n_samples, n_vars), one per client
    global_skeleton: output of run_stage3 (symmetric boolean matrix)
    """
    # 1: every client orients the global skeleton on its own data
    all_n_samples = []
    all_dags = []
    for c in  range(len(client_data)):
      all_dags.append(client_orient(client_data[c], global_skeleton))
      all_n_samples.append(client_data[c].shape[0])

    # 2: server: weighted vote per direction (same vote as stage 3)
    totals = vote_matrix(all_dags, all_n_samples)
    total_weight = sum(client_weight(n) for n in all_n_samples)

    # 3: keep the direction with more votes per skeleton edge, then break any cycles
    dag = orient_edges(totals, global_skeleton, total_weight=total_weight)
    return break_cycles(dag, totals)
