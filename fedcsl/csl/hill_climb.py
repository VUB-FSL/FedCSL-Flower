"""Local orientation for FedCSL round 2: constrained hill climbing with tabu search.

Replaces MATLAB's fedcsl_orient_local.m. Implements the same search rules as
the hill climber FedCSL uses (Mens X Machina toolbox), written from the rules
below, not translated from the GPL source:

  * Start from the empty graph. Score = sum of BDeu local scores (bdeu.py).
  * Candidate edges: only x -> y with x > y and (x, y) in the skeleton
    (MATLAB's candidate-parent matrix tril(skeleton)).
  * Moves on a candidate edge x -> y:
        add      x -> y   if x and y are not connected
        delete   x -> y   if it exists
        reverse  x -> y   (to y -> x) if it exists
    An edge in the other direction (y -> x, only reachable by reversing) is
    never moved again.
  * Each step takes the best move, even if it lowers the score. Ties (score
    changes within TIE_TOL): for each move type, the first candidate edge in
    column order (by y, then x) wins; between move types, add beats delete
    beats reverse.
  * A move is skipped if it creates a cycle or a graph in the tabu list (the
    last 100 graphs, starting with the empty one); then the next best is tried.
  * Stops after 15 steps in a row without improving the best score (by more
    than 1e-10), or when no move is possible. Returns the best graph seen.
"""
from collections import deque

import numpy as np

from fedcsl.csl.bdeu import bdeu_local_score

ADD, DELETE, REVERSE = 0, 1, 2

# Score changes closer than this count as a tie. Many moves are mathematically
# tied (BDeu gives equivalent graphs the same score), and floating-point noise
# (~1e-11 here) must not decide between them: the first one in order wins, as in MATLAB.
TIE_TOL = 1e-8


def _first_max(values):
    """(max value, index of the first value within TIE_TOL of it); (nan, -1) if all NaN."""
    if np.all(np.isnan(values)):
        return np.nan, -1
    m = np.nanmax(values)
    k = int(np.flatnonzero(values >= m - TIE_TOL)[0])
    return values[k], k


def _creates_cycle(S, src, dst):
    """True if adding src -> dst to S would create a cycle (dst already reaches src)."""
    stack, seen = [dst], {dst}
    while stack:
        u = stack.pop()
        if u == src:
            return True
        for v in np.flatnonzero(S[u]):
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return False


def hill_climb(data, skeleton, n_levels=None, ess=10.0, tabu_length=100, max_barren=15, trace=None):
    """Orient the skeleton on one client's data.

    Args:
        data: (n_samples, n_vars) int array, values 0-based.
        skeleton: (n_vars, n_vars) symmetric 0/1 array from the server.
        n_levels: states per variable; default data.max(axis=0) + 1 (= MATLAB's max(data)).
        ess, tabu_length, max_barren: MATLAB defaults 10, 100, 15.
        trace: optional list; if given, each accepted move is appended as
            (move, x, y, total score) with move "ADD"/"DEL"/"REV" (for debugging).

    Returns:
        A: (n_vars, n_vars) float 0/1 array, A[x, y] = 1 means x -> y (same as MATLAB).
    """
    data = np.asarray(data, dtype=int)
    n = data.shape[1]
    if n_levels is None:
        n_levels = data.max(axis=0) + 1
    skeleton = np.asarray(skeleton) > 0.5

    # Candidate edges x -> y (x > y), in MATLAB's column order: by y, then x
    cand = sorted(((x, y) for x in range(n) for y in range(n) if x > y and skeleton[x, y]),
                  key=lambda e: (e[1], e[0]))

    cache = {}

    def score(i, parents):
        key = (i, tuple(sorted(parents)))
        if key not in cache:
            cache[key] = bdeu_local_score(data, i, list(key[1]), n_levels, ess)
        return cache[key]

    def parents(S, i):
        return np.flatnonzero(S[:, i]).tolist()

    S = np.zeros((n, n), dtype=bool)
    local = [score(i, []) for i in range(n)]
    best_S, best_score = S.copy(), sum(local)
    tabu = deque([S.tobytes()], maxlen=tabu_length)
    barren = 0

    while True:
        # Score change of every move on every candidate edge (NaN = not possible)
        delta = np.full((3, len(cand)), np.nan)
        for k, (x, y) in enumerate(cand):
            if not S[x, y] and not S[y, x]:
                delta[ADD, k] = score(y, parents(S, y) + [x]) - local[y]
            if S[x, y]:
                py = [p for p in parents(S, y) if p != x]
                delta[DELETE, k] = score(y, py) - local[y]
                delta[REVERSE, k] = (score(x, parents(S, x) + [y]) - local[x]) + (score(y, py) - local[y])

        # Best move that is acyclic and not tabu
        move = None
        while True:
            best_per_type = [_first_max(d) for d in delta]
            values = np.array([v for v, _ in best_per_type])
            if np.all(np.isnan(values)):
                break                                   # no move left
            a = _first_max(values)[1]                   # ties: add, then delete, then reverse
            k = best_per_type[a][1]
            x, y = cand[k]

            S_new = S.copy()
            if a == ADD:
                S_new[x, y] = True
                ok = not _creates_cycle(S, x, y)
            elif a == DELETE:
                S_new[x, y] = False
                ok = True
            else:
                S_new[x, y] = False
                ok = not _creates_cycle(S_new, y, x)    # x must not still reach y
                S_new[y, x] = True
            if ok and S_new.tobytes() not in tabu:
                move = (a, x, y, S_new)
                break
            delta[a, k] = np.nan                        # try the next best

        if move is None:
            break

        a, x, y, S = move
        local[y] = score(y, parents(S, y))
        if a == REVERSE:
            local[x] = score(x, parents(S, x))
        tabu.append(S.tobytes())

        total = sum(local)
        if trace is not None:
            trace.append((("ADD", "DEL", "REV")[a], int(x), int(y), total))
        if total > best_score and abs(total - best_score) > 1e-10:
            best_S, best_score, barren = S.copy(), total, 0
        else:
            barren += 1
        if barren == max_barren:
            break

    return best_S.astype(float)
