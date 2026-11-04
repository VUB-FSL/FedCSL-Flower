"""Offline FedCSL (fedcsl/offline.py) must reproduce the Flower results.

Expected values = Flower end-to-end runs of the Python port on the same client
data (fixtures), see README "Python port": Sachs 3 / 0.8235, Child 1 / 0.9600,
Alarm 6 / 0.8989.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest tests/test_fedcsl_offline.py -v -s
"""
import glob
import os

import numpy as np
import pytest

from fedcsl.evaluation import MetricsDAG
from fedcsl.offline import run_fedcsl

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")

FLOWER_RESULTS = {          # fixture folder -> (SHD, F1) from the Flower runs
    "sachs_3": (3, 0.8235),
    "child_5": (1, 0.9600),
    "alarm_8": (6, 0.8989),
}


@pytest.mark.skipif(not REF_DIR, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
@pytest.mark.parametrize("name", list(FLOWER_RESULTS))
def test_offline_matches_flower(name):
    folder = os.path.join(REF_DIR, name)
    files = sorted(glob.glob(os.path.join(folder, "round1_client*.npz")))
    client_data = [np.load(f)["dataset"].astype(int) - 1 for f in files]     # 1-based -> 0-based
    B_true = np.load(os.path.join(folder, "true_dag.npy")) > 0

    dag = run_fedcsl(client_data)
    m = MetricsDAG(dag.astype(float), B_true.astype(float)).metrics
    print(f"\n{name} offline FedCSL: SHD {m['shd']}, F1 {m['F1']:.4f}")

    shd, f1 = FLOWER_RESULTS[name]
    assert m["shd"] == shd
    assert abs(m["F1"] - f1) < 1e-4
