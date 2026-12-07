"""Tests that FedCSL uses the same metric code as FedDAG (MetricsDAG)."""

import numpy as np

from fedcsl.datasets import get_true_dag
from fedcsl.evaluation import MetricsDAG
from fedcsl.metrics import compute_h, is_dag


def _child():
    return get_true_dag({"dataset": "child"}).astype(float)


def test_perfect_recovery():
    B = _child()
    m = MetricsDAG(B.copy(), B.copy()).metrics
    assert m["shd"] == 0
    assert abs(m["F1"] - 1.0) < 1e-9
    assert abs(m["tpr"] - 1.0) < 1e-9
    assert abs(m["gscore"] - 1.0) < 1e-9


def test_missing_edges_increase_shd():
    B = _child()
    pred = B.copy()
    cut = list(zip(*np.where(B > 0)))[:4]
    for i, j in cut:
        pred[i, j] = 0
    m = MetricsDAG(pred.copy(), B.copy()).metrics
    assert m["shd"] == 4
    assert m["tpr"] < 1.0


def test_is_dag_helper():
    B = _child()
    assert is_dag(B)
    assert compute_h((B > 0).astype(float)) < 1e-5  # benchmark is acyclic
    # introduce a 2-cycle → not a DAG
    cyc = np.zeros((3, 3)); cyc[0, 1] = cyc[1, 0] = 1
    assert not is_dag(cyc)
    assert compute_h(cyc) > 1e-5
    # 10-cycle: compute_h is 1/9! = 2.76e-6 < 1e-5, so exact is_dag must still reject it
    cyc10 = np.zeros((10, 10))
    for i in range(10):
        cyc10[i, (i + 1) % 10] = 1.0
    assert not is_dag(cyc10)
