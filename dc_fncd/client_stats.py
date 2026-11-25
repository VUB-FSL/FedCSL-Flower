"""dc_fncd/client_stats.py - DC-FNCD client maths (no Flower).

What one client computes on its OWN data when the server asks for it. Nothing here
sends data or residuals: only characteristic-function (CF) averages leave the client.

Follows the numbers of Guo's code (Code_DC_FNCD/dc_fncd_speed.py, PrivacyPreservingClient,
numpy backend) step by step, so the Flower port gives exactly the same graph:
  * frequencies drawn once with np.random.seed(random_state) (same seed on every client
    -> same frequencies everywhere)
  * columns used as float32, KNN residuals (ball_tree) with the same residual cache
    (128 entries, oldest half removed when full), because which residual is reused
    can change the last digits
  * permutations of Y with RandomState(random_state + client index), in chunks of 50

Two request types:
  "ci"  : CF averages for the CI test of X and Y given Z, plus the permuted joint CF
  "anm" : CF averages for the ANM statistic of cause -> effect
"""

import numpy as np
from sklearn.neighbors import KNeighborsRegressor

CACHE_SIZE = 128        # same as Guo's default cache_size
PERM_CHUNK = 50         # Guo computes the permutations in chunks of 50 (memory)
FREQUENCY_SCALE = 1.0   # sigma_omega in the paper


def make_client_state(data, n_frequencies, n_neighbors, random_state):
    """Everything a client keeps between rounds: its data, frequencies and residual cache."""
    np.random.seed(random_state)
    freq_s = np.random.randn(n_frequencies) * FREQUENCY_SCALE
    freq_t = np.random.randn(n_frequencies) * FREQUENCY_SCALE
    return {
        "data": data,
        "n_samples": data.shape[0],
        "n_neighbors": n_neighbors,
        "freq_s": freq_s,
        "freq_t": freq_t,
        "residual_cache": {},
    }


# ----------------------------------------------------------------------------
# KNN residuals (with Guo's cache behaviour)
# ----------------------------------------------------------------------------

def _knn_residual(x, z, n_neighbors):
    """Residual of x (n x 1) after a KNN regression on z (n x |Z|)."""
    n = len(x)
    k = min(n_neighbors, n - 1)
    residual = np.zeros_like(x)
    knn = KNeighborsRegressor(n_neighbors=k, algorithm="ball_tree", n_jobs=1)
    knn.fit(z, x[:, 0])
    residual[:, 0] = x[:, 0] - knn.predict(z)
    return residual


def _cache_key(var, var_z):
    """Cache key: the variable and the SORTED conditioning set (like Guo)."""
    return (var, tuple(sorted(var_z)))


def _cache_put(state, var, var_z, residual):
    """Store a residual; cache full -> remove the oldest half (Guo's _set_cached_residual)."""
    cache = state["residual_cache"]
    if len(cache) >= CACHE_SIZE:
        old_keys = list(cache.keys())[:CACHE_SIZE // 2]
        for old_key in old_keys:
            del cache[old_key]
    cache[_cache_key(var, var_z)] = residual


def _get_x_y(state, var_x, var_y, var_z):
    """X and Y columns (float32), replaced by their residuals on Z when Z is not empty.

    Same steps as Guo: look up X and Y in the cache FIRST, then compute and store the
    missing ones (X before Y). A new residual uses the columns of Z in the order given.
    """
    data = state["data"]
    x = data[:, var_x:var_x + 1].astype(np.float32)
    y = data[:, var_y:var_y + 1].astype(np.float32)
    if not var_z:
        return x, y

    cache = state["residual_cache"]
    cached_x = cache.get(_cache_key(var_x, var_z))
    cached_y = cache.get(_cache_key(var_y, var_z))

    if cached_x is not None:
        x = cached_x
    else:
        z = data[:, var_z].astype(np.float32)
        x = _knn_residual(x, z, state["n_neighbors"])
        _cache_put(state, var_x, var_z, x)

    if cached_y is not None:
        y = cached_y
    else:
        z = data[:, var_z].astype(np.float32)
        y = _knn_residual(y, z, state["n_neighbors"])
        _cache_put(state, var_y, var_z, y)

    return x, y


# ----------------------------------------------------------------------------
# Characteristic-function averages
# ----------------------------------------------------------------------------

def _cf(x, freqs):
    """Mean over samples of cos and sin of (x * freq), one value per frequency."""
    tx = x.flatten().reshape(-1, 1) * freqs.reshape(1, -1)
    return np.mean(np.cos(tx), axis=0), np.mean(np.sin(tx), axis=0)


def _joint_cf(x, y, freq_s, freq_t):
    """Mean over samples of cos and sin of (x * freq_s + y * freq_t)."""
    sx = x.flatten().reshape(-1, 1) * freq_s.reshape(1, -1)
    ty = y.flatten().reshape(-1, 1) * freq_t.reshape(1, -1)
    arg = sx + ty
    return np.mean(np.cos(arg), axis=0), np.mean(np.sin(arg), axis=0)


def _permuted_joint_cf(x, y, n_permutations, perm_seed, freq_s, freq_t):
    """Joint CF for B permutations of y (x stays), computed in chunks of 50 like Guo."""
    x_flat = x.flatten()
    y_flat = y.flatten()
    n = len(x_flat)

    rng = np.random.RandomState(perm_seed)
    perm_list = []
    for _ in range(n_permutations):
        perm_list.append(rng.permutation(n))
    perm_indices = np.array(perm_list)

    chunk = min(PERM_CHUNK, n_permutations)
    real_parts = []
    imag_parts = []
    for start in range(0, n_permutations, chunk):
        end = min(start + chunk, n_permutations)
        y_perm = y_flat[perm_indices[start:end]]                           # (b, n)
        sx = np.outer(x_flat, freq_s)                                      # (n, L)
        ty = y_perm[:, :, np.newaxis] * freq_t[np.newaxis, np.newaxis, :]  # (b, n, L)
        arg = sx[np.newaxis, :, :] + ty
        real_parts.append(np.mean(np.cos(arg), axis=1))
        imag_parts.append(np.mean(np.sin(arg), axis=1))
    return np.vstack(real_parts), np.vstack(imag_parts)


# ----------------------------------------------------------------------------
# The two requests
# ----------------------------------------------------------------------------

def ci_statistics(state, var_x, var_y, var_z, n_permutations, perm_seed):
    """Answer to a "ci" request: CF averages of X, Y, (X, Y) and of (X, permuted Y).

    Guo asks the client twice (compute_ci_statistics, then compute_permutation_statistics);
    here both are in one reply. The residuals are looked up twice, in the same order as in
    Guo's two calls, so the residual cache behaves exactly the same.
    """
    freq_s = state["freq_s"]
    freq_t = state["freq_t"]

    # part 1 (Guo: compute_ci_statistics)
    x, y = _get_x_y(state, var_x, var_y, var_z)
    phi_x_real, phi_x_imag = _cf(x, freq_s)
    phi_y_real, phi_y_imag = _cf(y, freq_t)
    phi_xy_real, phi_xy_imag = _joint_cf(x, y, freq_s, freq_t)

    # part 2 (Guo: compute_permutation_statistics)
    x, y = _get_x_y(state, var_x, var_y, var_z)
    perm_real, perm_imag = _permuted_joint_cf(x, y, n_permutations, perm_seed, freq_s, freq_t)

    return {
        "n_samples": state["n_samples"],
        "phi_x_real": phi_x_real, "phi_x_imag": phi_x_imag,
        "phi_y_real": phi_y_real, "phi_y_imag": phi_y_imag,
        "phi_xy_real": phi_xy_real, "phi_xy_imag": phi_xy_imag,
        "perm_xy_real": perm_real, "perm_xy_imag": perm_imag,
    }


def anm_statistics(state, cause, effect):
    """Answer to an "anm" request: CF averages of the KNN residual of effect on cause."""
    data = state["data"]
    c = data[:, cause:cause + 1].astype(np.float32)
    e = data[:, effect:effect + 1].astype(np.float32)

    k = min(state["n_neighbors"], len(c) - 1)
    knn = KNeighborsRegressor(n_neighbors=k, algorithm="ball_tree", n_jobs=1)
    knn.fit(c, e.ravel())
    residual = e - knn.predict(c).reshape(-1, 1)

    phi_res_real, phi_res_imag = _cf(residual, state["freq_s"])
    phi_cause_real, phi_cause_imag = _cf(c, state["freq_t"])
    phi_joint_real, phi_joint_imag = _joint_cf(residual, c, state["freq_s"], state["freq_t"])

    return {
        "n_samples": state["n_samples"],
        "phi_res_real": phi_res_real, "phi_res_imag": phi_res_imag,
        "phi_cause_real": phi_cause_real, "phi_cause_imag": phi_cause_imag,
        "phi_joint_real": phi_joint_real, "phi_joint_imag": phi_joint_imag,
    }
