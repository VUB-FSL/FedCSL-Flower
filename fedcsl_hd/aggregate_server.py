"""Server-side aggregation for FedCSL-HD: weighted votes over the clients.

Every stage of FedCSL-HD merges the clients' results the same way (paper,
Eq. 1 and 2):
* client c gets weight W_c = log(|D_c|), its number of samples
* for every pair of variables (i, j), client c votes
        +W_c  if its matrix has a 1 at (i, j)
        -W_c  if it has a 0
* the server adds up the votes; the pair is kept if the total is > 0
"""
import numpy as np


def client_weight(n_samples):
    """W_c = log(|D_c|), Eq. (1)."""
    return float(np.log(n_samples))


def weighted_vote(matrices, weights):
    """Sum of the clients' votes for every pair (i, j).

    Args:
        matrices: list of (n_vars, n_vars) 0/1 arrays, one per client.
        weights: list of client weights W_c, same order as `matrices`.

    Returns:
        (n_vars, n_vars) float array: for each (i, j), the sum over clients of
        +W_c where the client's matrix is 1 and -W_c where it is 0.
        The diagonal (i == j) is 0.
    """
    n_vars = np.asarray(matrices[0]).shape[0]
    total = np.zeros((n_vars, n_vars))

    # 1. For every client c (matrix M, weight w):
    #       where M is 1 -> add +w to total, where M is 0 -> add -w
    #    Hint: np.where(M > 0.5, w, -w) gives the client's vote matrix in one line.

    for M, w in zip(matrices, weights):
        for i in range(n_vars):
            for j in range(n_vars):
                if M[i,j] == 1:
                    total[i,j] += w
                else:
                    total[i,j] -= w

    # 2. Set the diagonal of total to 0 (a variable is never paired with itself).
    np.fill_diagonal(total, 0)

    return total


def merge_skeletons(skeletons, weights):
    """Eq. (2): keep an edge if the weighted vote over the clients is > 0.

    Args:
        skeletons: list of (n_vars, n_vars) symmetric 0/1 arrays, one per client.
        weights: list of client weights W_c.

    Returns:
        (n_vars, n_vars) symmetric bool array, the merged skeleton.
    """
    return weighted_vote(skeletons, weights) > 0
