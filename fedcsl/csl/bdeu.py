"""BDeu local score for FedCSL round 2 (local orientation).

Same score as the MATLAB `bdeulocalscorer` that FedCSL's hill climbing uses:
  * BDeu with equivalent sample size (ESS) 10, uniform prior counts
  * plus a structure prior: log(1 / (ESS + 1)) per parent, which penalises
    every extra edge (prior network = empty graph)
  * number of states per variable = max value in the client's data
    (MATLAB's `max(dataset)`), not only the states that actually occur

The formula is the standard BDeu score (Heckerman et al., 1995); written from
the formula, not translated from the GPL MATLAB file.
"""
import numpy as np
from scipy.special import gammaln


def bdeu_local_score(data, target, parents, n_levels, ess=10.0):
    """Log BDeu score of `target` given `parents`, including the edge penalty.

    Args:
        data: (n_samples, n_vars) int array, values 0-based (0 .. n_levels-1).
        target: index of the child variable (0-based).
        parents: list/tuple of parent indices (0-based), may be empty.
        n_levels: number of states per variable, e.g. data.max(axis=0) + 1
            (= MATLAB's ns = max(data) on the 1-based data).
        ess: equivalent sample size (MATLAB default: 10).

    Returns:
        float: structure prior + log marginal likelihood for this family.
    """
    parents = list(parents)
    r = int(n_levels[target])                                   # states of the child
    q = int(np.prod([n_levels[p] for p in parents])) if parents else 1   # parent configurations

    # Index of each sample's parent configuration (0 .. q-1); all 0 without parents.
    if parents:
        cfg = np.ravel_multi_index(data[:, parents].T, [int(n_levels[p]) for p in parents])
    else:
        cfg = np.zeros(data.shape[0], dtype=np.int64)

    # Counts N_ijk: rows = parent configuration, columns = child state.
    N_ijk = np.bincount(cfg * r + data[:, target], minlength=q * r).reshape(q, r)
    N_ij = N_ijk.sum(axis=1)

    # Uniform BDeu prior counts.
    a_ijk = ess / (q * r)
    a_ij = ess / q

    likelihood = (np.sum(gammaln(a_ij) - gammaln(a_ij + N_ij))
                  + np.sum(gammaln(a_ijk + N_ijk) - gammaln(a_ijk)))

    # Structure prior: one penalty per parent.
    prior = len(parents) * np.log(1.0 / (ess + 1.0))

    return float(prior + likelihood)
