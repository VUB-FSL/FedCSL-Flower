"""Client weight for FedCSL round 1.

Python port of calculate_weight.m (Guo's original MATLAB code for FedCSL).
"""
import numpy as np


def calculate_weight(p_values, alpha):
    """Turn a client's p-values into one weight between 0 and 1.

    Each p-value is mapped to a "confidence" score: close to 0 when the test
    result is borderline (p near alpha), close to 1 when it is clear-cut.
    The client's weight is the mean of these scores.

    Args:
        p_values: 1-D array of unconditional p-values, one per variable pair
            (each pair counted once, like FedCSL.m's `p_values(i:end)`).
            May contain NaN.
        alpha: significance level of the independence tests.

    Returns:
        The client weight (float). NaN if every p-value is NaN, as in MATLAB.
    """
    p = np.asarray(p_values, dtype=float)

    # 1. Map each non-NaN p-value to [0, 1]:
    #    - p > alpha (independent):  (p - alpha) / (1 - alpha)
    #    - p <= alpha (dependent):    1 - p / alpha
    #    Skip NaN values.

    p_new = []
    for value in p: 
        if np.isnan(value):
            continue #drop NaN values
        if value > alpha: #independent
            p_new.append((value - alpha) / (1 - alpha))
        elif value <= alpha: #dependent
            p_new.append((1 - value / alpha))

    # 3. Return the mean of what is left.
    weight = np.mean(p_new)

    return weight