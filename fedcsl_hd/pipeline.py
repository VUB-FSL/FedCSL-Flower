"""
FedCSL-HD: all four stages in order (offline simulation, no Flower).

  stage 1: unified clusters           -> clusters
  stage 2: skeleton per cluster (PC)  -> skeleton + separating sets per client
  stage 3: global skeleton            -> global skeleton
  stage 4: orientation                -> final DAG

In the Flower version, the server runs the same stages as rounds, in this order.
"""

from fedcsl_hd.stage1 import pef_cluster, run_stage1
from fedcsl_hd.stage2 import run_stage2
from fedcsl_hd.stage3 import run_stage3
from fedcsl_hd.stage4 import run_stage4


def run_fedcsl_hd(client_data, clustering="auto", min_vars=25, k_max=20,
                  alpha=0.01, max_sx=3, max_k=3):
    """Run FedCSL-HD on the clients' data and return the final DAG.

    client_data: list of (n_samples, n_vars) int arrays, one per client, 0-based
    clustering:  "auto", "pef" or "none" (see run_stage1)
    min_vars:    "auto" clusters only above this number of variables
    k_max:       maximum number of clusters for PEF (hyperparameter to tune)
    alpha:       significance level of the independence tests (stages 2 and 3)
    max_sx:      last PC level in stage 2
    max_k:       largest conditioning set in HITON-PC (stage 3)

    Returns (dag, clusters):
      dag:      (n_vars, n_vars) bool array, dag[u, v] = True means u -> v
      clusters: the unified clusters from stage 1 (useful for reporting)
    """
    # PEF with the chosen k_max, as a function of the data only (what run_stage1 expects)
    def cluster_fn(data):
        return pef_cluster(data, k_max=k_max)

    # stage 1
    clusters = run_stage1(client_data, cluster_fn, clustering, min_vars)

    # stage 2
    skeleton, sepsets = run_stage2(client_data, clusters, alpha, max_sx)

    # stage 3
    global_skeleton = run_stage3(client_data, clusters, skeleton, sepsets, alpha, max_k)

    # stage 4
    dag = run_stage4(client_data, global_skeleton)

    return dag, clusters

