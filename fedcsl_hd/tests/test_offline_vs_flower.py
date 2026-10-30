"""Offline FedCSL-HD stages 1-4 on the same client data as the Flower runs.

The FedCSL fixtures (child_5, alarm_8) hold each client's data, recorded from
Flower runs with the same configs. Running the offline functions on them must
give exactly what the Flower version prints at the end of its run.

Run (from the repo folder):
    $env:FEDCSL_REFERENCE_DIR = "C:\\...\\fixtures\\fedcsl"
    python -m pytest fedcsl_hd/tests/test_offline_vs_flower.py -v -s
"""
import glob
import os

import numpy as np
import pytest

from fedcsl_hd.stage1 import pef_cluster, run_stage1
from fedcsl_hd.stage2 import run_stage2
from fedcsl_hd.stage3 import run_stage3
from fedcsl_hd.stage4 import is_dag, run_stage4
from fedcsl.evaluation import MetricsDAG

REF_DIR = os.environ.get("FEDCSL_REFERENCE_DIR")


def load_fixture(name):
    """Client data (0-based) + true DAG of one fixture folder, e.g. 'child_5'."""
    folder = os.path.join(REF_DIR, name)
    files = sorted(glob.glob(os.path.join(folder, "round1_client*.npz")))
    client_data = [np.load(f)["dataset"].astype(int) - 1 for f in files]     # 1-based -> 0-based
    B_true = np.load(os.path.join(folder, "true_dag.npy")) > 0
    return client_data, B_true


def report(name, skeleton, B_true):
    """Print the same line as the Flower server (_report_skeleton)."""
    true_skel = B_true | B_true.T
    n_vars = skeleton.shape[0]
    pairs = [(x, y) for x in range(n_vars) for y in range(x + 1, n_vars)]
    missing = [p for p in pairs if true_skel[p] and not skeleton[p]]
    extra = [p for p in pairs if skeleton[p] and not true_skel[p]]
    print(f"  {name}: true edges {int(true_skel.sum() // 2)}, found {int(skeleton.sum() // 2)}, "
          f"missing {len(missing)} {missing}, extra {len(extra)} {extra}")


def run_offline(name, client_data, B_true, cluster_fn=None):
    """Stages 1-4 offline with the Flower defaults, print the results."""
    if cluster_fn is None:
        clusters = run_stage1(client_data)
    else:
        clusters = run_stage1(client_data, cluster_fn=cluster_fn)
    skeleton, sepsets = run_stage2(client_data, clusters)
    global_skeleton = run_stage3(client_data, clusters, skeleton, sepsets)
    dag = run_stage4(client_data, global_skeleton)

    print(f"\n{name} offline: clusters = {clusters}")
    report("stage 2 skeleton", skeleton, B_true)
    report("stage 3 global skeleton", global_skeleton, B_true)

    # final DAG, same metric code as the Flower server
    m = MetricsDAG(dag.astype(float), B_true.astype(float)).metrics
    print(f"  stage 4 final DAG: {int(dag.sum())} arrows, is_dag {is_dag(dag)}, "
          f"SHD {m['shd']}, F1 {m['F1']:.4f}")


@pytest.mark.skipif(not REF_DIR, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
def test_child_5_offline():
    client_data, B_true = load_fixture("child_5")
    run_offline("Child (5 clients)", client_data, B_true)       # auto -> no clustering


@pytest.mark.skipif(not REF_DIR, reason="set FEDCSL_REFERENCE_DIR to the fixtures\\fedcsl folder")
def test_alarm_8_offline():
    client_data, B_true = load_fixture("alarm_8")

    def cluster_fn(data):
        return pef_cluster(data, k_max=20)                       # Flower default k-max

    run_offline("Alarm (8 clients)", client_data, B_true, cluster_fn)   # auto -> pef (37 > 25)
