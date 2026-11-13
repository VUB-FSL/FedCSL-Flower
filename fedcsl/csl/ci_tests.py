"""G² conditional independence test, ported from my_g2test.m (Guo's original MATLAB code)."""
import numpy as np
from scipy.special import gammaincc


def g2_test(x, y, s, data, n_levels, min_per_cell=5):
    """Test whether variables x and y are independent given the set s.

    data     : (n_samples, n_vars) integer array, values 0 .. n_levels-1
    x, y     : column indices (0-based)
    s        : list of column indices to condition on (may be empty)
    n_levels : number of values of each variable

    Returns (p_value, statistic). p_value is NaN if the test is unreliable.
    """
    s = list(s)                                  # so [x, y] + s works, even if s is a tuple or empty
    data = np.asarray(data, dtype=int)           # values are used as positions in the table
    n_levels = np.asarray(n_levels, dtype=int)   # so n_levels[s] and n_levels[cols] work with lists

    # 1. Reliability check: n_samples / product of n_levels of x, y and s
    #    must be >= min_per_cell, otherwise return (nan, nan)

    n_samples = data.shape[0]
    n_cells = n_levels[x] * n_levels[y] * np.prod(n_levels[s])
    if n_samples / n_cells < min_per_cell:
        return (np.nan, np.nan)

    # 2. Count table: how often each combination of values of (x, y, s) occurs
    
    cols = [x, y] + s # combine column numbers
    counts = np.zeros(tuple(n_levels[cols])) # fetch nbr of values of each column, convert into tuple and make a table
    np.add.at(counts, tuple(data[:, c] for c in cols), 1) # count how many rows fall into each cell

    # 3. Expected counts: (count of x,s) * (count of y,s) / (count of s)
    
    count_xs = counts.sum(axis=1, keepdims=True)   # x totals per s: add up over y
    count_ys = counts.sum(axis=0, keepdims=True)   # y totals per s: add up over x
    count_s = count_xs.sum(axis=0, keepdims=True)  # rows per s: add up over x and y
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = count_xs * count_ys / count_s   # expected count for every cell

    # 4. Degrees of freedom: free cells per subgroup, (levels_x-1)*(levels_y-1),
    #    not counting unseen values (as in MATLAB). df = 0 → independent.

    nx, ny = n_levels[x], n_levels[y]
    unseen_x = (count_xs.reshape(nx, -1) == 0).sum(axis=0)   # per subgroup: how many x values never occur
    unseen_y = (count_ys.reshape(ny, -1) == 0).sum(axis=0)   # same for y
    df = np.sum(np.maximum(nx - 1 - unseen_x, 0) * np.maximum(ny - 1 - unseen_y, 0))
    if df == 0:
        return 1.0, 0.0

    # 5. G² score: how far the real counts are from the expected ones (0 = unrelated)
    
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = counts * np.log(counts / expected)
    statistic = 2.0 * np.nansum(terms)

    # 6. p-value: chance of a G² score this large if x and y were unrelated
    #    (small = dependent). MATLAB: gammainc(stat/2, df/2, 'upper')
    
    p_value = gammaincc(df / 2.0, statistic / 2.0) # gammaincc turns G² and df into proba
    return float(p_value), float(statistic)