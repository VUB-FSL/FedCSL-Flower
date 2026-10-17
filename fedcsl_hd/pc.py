"""PC skeleton search, one conditioning-set size (level) at a time.

FedCSL-HD stage 2 runs PC level by level: each client prunes its cluster
skeletons at level l, the server merges them, and the merged skeleton is the
start for level l + 1. So we need one PC level as a separate function.

Uses the G² test from FedCSL (fedcsl.csl.ci_tests), so the independence tests
are the same as in FedCSL.

"PC-stable" variant: the neighbours used to build conditioning sets are fixed
at the start of the level, so the result does not depend on the order in which
edges are visited.
"""
from itertools import combinations

import numpy as np

from fedcsl.csl.ci_tests import g2_test


def pc_level(data, skeleton, level, n_levels, alpha=0.01, sepsets=None):
    """Remove the edges that become independent at conditioning-set size `level`.

    Args:
        data: (n_samples, n_vars) int array, values 0-based.
        skeleton: (n_vars, n_vars) symmetric bool array, the current skeleton.
            Only its edges are tested; variables outside a cluster simply
            have no edges.
        level: size of the conditioning sets tried (0, 1, 2, ...).
        n_levels: states per variable (data.max(axis=0) + 1).
        alpha: significance level.
        sepsets: dict {(x, y): tuple} of separating sets found so far, or None.

    Returns:
        (new_skeleton, sepsets): the pruned skeleton (a copy) and the updated
        separating sets, stored under (x, y) with x < y.
    """
    skeleton = np.asarray(skeleton, dtype=bool)
    new_skeleton = skeleton.copy()
    sepsets = dict(sepsets) if sepsets else {}
    n_vars = skeleton.shape[0]

    # 1. Neighbours of every variable at the START of this level (PC-stable):
    #    adj[v] = list of variables connected to v in `skeleton` (not new_skeleton)

    adj = [] # adj[v] will be the list of v's neighbours
    for v in range(n_vars):
        neighbours = []
        for u in range(n_vars):
            if skeleton[v, u]: # True if v and u are connected
                neighbours.append(u)
        adj.append(neighbours)

    # 2. For every edge (x, y) with x < y in `skeleton`:
    #    - try both sides: conditioning sets from the neighbours of x (without y),
    #      then from the neighbours of y (without x)
    #    - skip a side if it has fewer than `level` neighbours
    #    - for every set Z of size `level` (itertools.combinations):
    #          p, _ = g2_test(x, y, list(Z), data, n_levels)
    #          if p > alpha  (independent; NaN counts as dependent):
    #              remove the edge from new_skeleton (both directions),
    #              store sepsets[(x, y)] = Z, and stop testing this edge

    for x in range(n_vars):
        for y in range(x + 1, n_vars):          # every pair once, with x < y
            if not skeleton[x, y]:
                continue                        # no edge between x and y: nothing to test

            # the two sides: neighbours of x (without y), neighbours of y (without x)
            side_x = []
            for v in adj[x]:
                if v != y:
                    side_x.append(v)

            side_y = []
            for v in adj[y]:
                if v != x:
                    side_y.append(v)

            removed = False
            for side in [side_x, side_y]:
                if len(side) < level:
                    continue                    # not enough neighbours for a set of this size

                for Z in combinations(side, level):
                    p, _ = g2_test(x, y, list(Z), data, n_levels)
                    if p > alpha:               # independent (NaN > alpha is False, so NaN keeps the edge)
                        new_skeleton[x, y] = False
                        new_skeleton[y, x] = False
                        sepsets[(x, y)] = Z
                        removed = True
                        break                   # stop trying more sets

                if removed:
                    break                       # stop trying the other side

    return new_skeleton, sepsets


def pc_skeleton(data, nodes, n_levels, alpha=0.01, max_level=3):
    """Plain (non-federated) PC skeleton on a subset of variables, for testing.

    Starts from the complete graph on `nodes` and runs pc_level for
    level = 0, 1, ..., max_level.
    """
    n_vars = data.shape[1]
    skeleton = np.zeros((n_vars, n_vars), dtype=bool)
    for x in nodes:
        for y in nodes:
            if x != y:
                skeleton[x, y] = True

    sepsets = {}
    for level in range(max_level + 1):
        skeleton, sepsets = pc_level(data, skeleton, level, n_levels, alpha, sepsets)
    return skeleton, sepsets
