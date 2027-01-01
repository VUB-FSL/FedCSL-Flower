"""Tests for the shared FedCSL data/partition layer."""

import numpy as np
import pytest

from fedcsl.datasets import load_partition
from fedcsl.datasets.partition import discretize, partition_sizes


def test_partition_sizes_unequal_matches_split_dataset_m():
    # total = num_samples * m; arithmetic progression (FedCSL paper Eq. 11)
    assert partition_sizes(1000, 5, "unequal") == [500, 750, 1000, 1250, 1500]
    assert partition_sizes(2400, 5, "unequal") == [1200, 1800, 2400, 3000, 3600]
    # client 0 has the least, client m-1 the most
    sizes = partition_sizes(1000, 5, "unequal")
    assert sizes == sorted(sizes)


def test_partition_sizes_equal():
    assert partition_sizes(1000, 5, "equal") == [1000, 1000, 1000, 1000, 1000]


def test_partition_sizes_single_client():
    assert partition_sizes(1000, 1, "unequal") == [1000]
    assert partition_sizes(1000, 1, "equal") == [1000]


def test_discretize_range_and_shape():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 6))
    out = discretize(X, n_bins=4, strategy="quantile")
    assert out.shape == X.shape
    assert out.dtype.kind == "i"
    assert out.min() >= 0 and out.max() <= 3  # codes in 0..n_bins-1


def test_discretize_constant_column_collapses():
    X = np.zeros((100, 3))
    X[:, 1] = np.arange(100)  # one varying column
    out = discretize(X, n_bins=4)
    assert len(np.unique(out[:, 0])) == 1  # constant column → single category


def test_benchmark_partition_discrete_and_deterministic():
    # sachs n_total = 400*5 = 2000 hits the sachs_2000.npy cache (fast, no sampling)
    cfg = {"dataset": "sachs", "num-clients": 5, "num-samples": 400,
           "data-seed": 2022, "partition-scheme": "unequal"}
    sizes = partition_sizes(400, 5, "unequal")
    for k in range(5):
        Xa = load_partition(k, 5, cfg)
        Xb = load_partition(k, 5, cfg)
        assert Xa.shape == (sizes[k], 11)      # sachs has 11 variables
        assert Xa.dtype.kind == "i"            # discrete integer codes
        assert Xa.min() >= 0
        assert np.array_equal(Xa, Xb)          # deterministic for a fixed seed


def test_simulation_partition_is_discretised():
    cfg = {"dataset": "simulation", "num-nodes": 8, "num-clients": 3,
           "num-samples": 400, "data-seed": 2022, "graph-seed": 42,
           "sem-type": "linear", "partition-scheme": "unequal", "n-bins": 4}
    X = load_partition(0, 3, cfg)
    sizes = partition_sizes(400, 3, "unequal")
    assert X.shape == (sizes[0], 8)
    assert X.dtype.kind == "i"
    assert X.max() <= 3  # discretised into n-bins=4 categories


def test_simulation_nonlinear_sem_type_and_noise_scale():
    base = {"dataset": "simulation", "num-nodes": 6, "num-clients": 2,
            "num-samples": 200, "data-seed": 7, "graph-seed": 42,
            "partition-scheme": "equal", "n-bins": 4, "nonlinear-type": "mlp"}
    X_mlp = load_partition(0, 2, {**base, "sem-type": "mlp"})
    X_quad = load_partition(0, 2, {**base, "sem-type": "quadratic"})
    assert not np.array_equal(X_mlp, X_quad), "quadratic must not silently run mlp"

    X_n1 = load_partition(0, 2, {**base, "sem-type": "mlp", "noise-scale": 0.1})
    X_n2 = load_partition(0, 2, {**base, "sem-type": "mlp", "noise-scale": 10.0})
    assert not np.array_equal(X_n1, X_n2), "noise-scale must affect simulated data"

    with pytest.raises(ValueError, match="Unknown sem-type"):
        load_partition(0, 2, {**base, "sem-type": "not-a-sem"})


def test_get_true_dag_prefers_data_dir(tmp_path):
    from fedcsl.datasets import get_true_dag, resolve_data_dimension

    custom_b = np.array([[0, 1, 0], [0, 0, 1], [0, 0, 0]], dtype=np.float32)
    np.save(tmp_path / "B_true.npy", custom_b)
    np.save(tmp_path / "client_0.npy", np.zeros((20, 3), dtype=np.float32))
    loaded = get_true_dag({"dataset": "simulation", "num-nodes": 10, "data-dir": str(tmp_path)})
    assert np.array_equal(loaded, custom_b)
    assert resolve_data_dimension({"dataset": "simulation", "num-nodes": 10, "data-dir": str(tmp_path)}) == 3


def test_env_var_precedence_for_true_dag_and_data_dir(tmp_path, monkeypatch):
    from fedcsl.datasets import get_true_dag, resolve_data_dimension

    dag_path = tmp_path / "env_dag.npy"
    env_b = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1], [0, 0, 0, 0]], dtype=np.float32)
    np.save(dag_path, env_b)
    monkeypatch.setenv("TRUE_DAG_PATH", str(dag_path))
    assert np.array_equal(get_true_dag({"dataset": "simulation", "num-nodes": 10}), env_b)
    assert resolve_data_dimension({"dataset": "simulation", "num-nodes": 10}) == 4


@pytest.mark.parametrize("samples, clients", [(1000, 8), (13, 12), (1, 5)])
def test_unequal_partitions_use_the_whole_pool(samples, clients):
    sizes = partition_sizes(samples, clients, "unequal")
    assert len(sizes) == clients
    assert sum(sizes) == samples * clients
    assert min(sizes) >= 1
    assert sizes == sorted(sizes)
