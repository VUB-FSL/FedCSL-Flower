"""Tests for DAG._random_permutation in fedcsl/datasets/simulation.py.

Synthetic, CPU-only, no fixtures. The module is loaded from its file, so the
package __init__ (which also imports the benchmark loaders) is not executed.
The oracle uses plain index loops (no matrix products) and each test restores
the global NumPy/random state.
"""

import importlib.util
import random
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

SIM_PATH = Path(__file__).resolve().parents[1] / "fedcsl" / "datasets" / "simulation.py"
DIMS = [1, 2, 3, 10, 37, 64]
SEEDS = [0, 1, 42, 2022]


@pytest.fixture(scope="module")
def sim():
    spec = importlib.util.spec_from_file_location("_simulation_under_test", SIM_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(autouse=True)
def restore_global_rng():
    np_state, py_state = np.random.get_state(), random.getstate()
    yield
    np.random.set_state(np_state)
    random.setstate(py_state)


def _binary(d, seed, dtype=np.float64):
    rng = np.random.default_rng(1000 * seed + d)
    return (rng.random((d, d)) < 0.4).astype(dtype)


def _seed_global(seed):
    np.random.set_state(np.random.RandomState(seed).get_state())


def _same_state(a, b):
    assert a[0] == b[0] and a[2:] == b[2:]
    assert np.array_equal(a[1], b[1])


def _oracle_permutation(M):
    """Draw as the implementation must, then permute with plain loops (no matmul)."""
    d = M.shape[0]
    P = np.random.permutation(np.eye(d))
    inv = [0] * d
    for i in range(d):
        inv[int(np.flatnonzero(P[i])[0])] = i
    out = np.empty((d, d), dtype=np.float64)
    for a in range(d):
        for b in range(d):
            out[a, b] = M[inv[a], inv[b]]
    return out


class _NoMatmul(np.ndarray):
    """Raises if a dense matrix product touches it, instead of running BLAS."""

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        if ufunc is np.matmul:
            raise AssertionError("dense matmul used for a pure index permutation")
        inputs = tuple(np.asarray(x) for x in inputs)
        return getattr(ufunc, method)(*inputs, **kwargs)


def test_no_dense_matmul(sim):
    # RED on the old P.T @ M @ P code (the guard raises, no BLAS call is made).
    M = _binary(10, 3)
    _seed_global(3)
    expected = _oracle_permutation(M)
    _seed_global(3)
    result = sim.DAG._random_permutation(M.view(_NoMatmul))
    assert np.array_equal(np.asarray(result), expected)


@pytest.mark.parametrize("lower", [False, True], ids=["full", "tril"])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("d", DIMS)
def test_matches_loop_oracle(sim, d, seed, lower):
    M = _binary(d, seed)
    if lower:
        M = np.tril(M, k=-1)
    before = M.copy()
    _seed_global(seed)
    expected = _oracle_permutation(M)
    state_expected = np.random.get_state()
    _seed_global(seed)
    actual = sim.DAG._random_permutation(M)
    _same_state(np.random.get_state(), state_expected)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert np.array_equal(actual, expected)
    assert np.array_equal(M, before)


@pytest.mark.parametrize("dtype", [np.float32, np.int64, np.bool_])
def test_other_input_dtypes_give_float64_like_the_dense_product(sim, dtype):
    M = _binary(10, 5, dtype)
    _seed_global(5)
    expected = _oracle_permutation(M)
    _seed_global(5)
    actual = sim.DAG._random_permutation(M)
    assert actual.dtype == np.float64
    assert np.array_equal(actual, expected)


@pytest.mark.parametrize(
    "n_nodes, n_edges, seed",
    [(2, 1, 0), (5, 4, 7), (10, 10, 42), (37, 37, 2022), (64, 128, 5)],
)
def test_er_graph_matches_loop_oracle(sim, n_nodes, n_edges, seed):
    wr, num = (0.5, 2.0), 5
    sim.set_random_seed(seed)
    G = nx.erdos_renyi_graph(n=n_nodes, p=2 * n_edges / n_nodes**2, seed=seed)
    B_und = nx.to_numpy_array(G)
    B_expected = _oracle_permutation(np.tril(_oracle_permutation(B_und), k=-1))
    state_after_B = np.random.get_state()
    W_expected = sim.DAG._BtoW_2(B_expected, n_nodes, wr, num)
    state_after_W = np.random.get_state()

    B_only = sim.DAG.er_graph(n_nodes, n_edges, None, seed, num)
    _same_state(np.random.get_state(), state_after_B)
    B, W = sim.DAG.er_graph(n_nodes, n_edges, wr, seed, num)
    _same_state(np.random.get_state(), state_after_W)

    assert B_only.dtype == B.dtype == B_expected.dtype and W.dtype == W_expected.dtype
    assert np.array_equal(B_only, B_expected) and np.array_equal(B, B_expected)
    assert np.array_equal(W, W_expected)
    assert int(B.sum()) == G.number_of_edges()
    assert nx.is_directed_acyclic_graph(nx.from_numpy_array(B, create_using=nx.DiGraph))
