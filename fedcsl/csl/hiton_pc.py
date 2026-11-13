"""HITON-PC (neighbour search), ported from HITONPC_G2_plus.m (Guo's original MATLAB code)."""
from itertools import combinations

import numpy as np

from fedcsl.csl.ci_tests import g2_test


def hiton_pc(data, target, n_levels, alpha=0.01, max_k=3, return_sepsets=False):
    """Find the neighbours (parents and children) of `target`.

    data     : (n_samples, n_vars) integer array, values 0 .. n_levels-1
    target   : column index of the variable whose neighbours we look for
    n_levels : number of values of each variable
    alpha    : significance level
    max_k    : largest conditioning-set size tried

    Returns (pc, p_values):
      pc       : list of neighbour indices
      p_values : p-value of target vs. every other variable, no conditioning set
    """
    n_vars = data.shape[1]

    # 1. Phase 1: test target vs. every other variable, no conditioning set.
    #    Keep the dependent ones (p <= alpha) as candidates; NaN counts as independent.
    #    Remember each candidate's strength: |G²| if dependent, else 0.

    candidates = []
    dependence = np.zeros(n_vars)
    p_values = []

    sepsets = {}

    for i in range(n_vars):
        if i != target:
            p, stat = g2_test(i, target, [], data, n_levels)
            p_values.append(p)
            if p <= alpha:
                candidates.append(i)
                dependence[i] = abs(stat)
            

    # 2. Sort the candidates by strength, strongest first.

    candidates = sorted(candidates, key=lambda i: dependence[i], reverse=True)
        
    # 3. Phase 2: add candidates one by one, then remove the indirect ones
    pc = [] # current neighbours
    for Y in candidates: # Y = the newly added candidate
        pc.append(Y)
        pc_tmp = list(pc) # working copy, neighbours get removed from here
        y_removed = False

        for X in reversed(pc): # re-check each neighbour, last added first
            others = [v for v in pc_tmp if v != X] # the other current neighbours
            x_removed = False

            for size in range(0, max_k + 1): # conditioning sets of size 0, 1, ..., max_k
                if size > len(others):
                    break
                for Z in combinations(others, size): # every set of that size
                    if X != Y and Y not in Z: # older neighbours: only sets containing Y
                        continue
                    p, _ = g2_test(X, target, list(Z), data, n_levels)
                    if p > alpha: # independent given Z: X was indirect, remove it
                        pc_tmp = others # (NaN > alpha is False, so NaN keeps X)
                        x_removed = True
                        
                        sepsets[X] = tuple(Z)   # new: remember why X was removed
                        
                        if X == Y:
                            y_removed = True
                        break
                if x_removed:
                    break # stop checking X

            if y_removed:
                break # Y itself was removed: stop the re-check

        pc = pc_tmp

    if return_sepsets:
        return pc, p_values, sepsets
    return pc, p_values
