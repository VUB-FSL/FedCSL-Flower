"""
FedCSL-HD client side in Flower (called from fedcsl/client_app.py when
algorithm = "fedcsl-hd").

The server sends a "stage" in the config of every round; the client runs the
matching local step on its own data and replies with the result:

  stage1           PEF clustering of the variables                -> labels
  stage2 (level)   one PC level on the received skeleton          -> pruned skeleton
  stage3-hiton     HITON-PC on the candidates                     -> neighbour matrix
  stage3-skeleton  stage 2 skeleton + rows of the boundary points -> client global skeleton
  stage3-conflict  vote per conflicting pair (separating sets)    -> 0/1 per pair
  stage4           hill climbing on the global skeleton           -> client DAG

Data that later rounds need stays on the client, in Flower's context.state,
stored as text (see state_utils.py): the separating sets (stage 2, extended by
HITON-PC in stage 3) and the HITON-PC neighbour sets (stage 3). The separating
sets never leave the client.
"""
import numpy as np
from flwr.app import ArrayRecord, ConfigRecord, Message, MetricRecord, RecordDict

from fedcsl_hd.pc import pc_level
from fedcsl_hd.stage1 import pef_cluster
from fedcsl_hd.stage3 import client_conflict_vote, client_global_skeleton, client_pc_sets, neighbours
from fedcsl_hd.stage4 import client_orient
from fedcsl_hd.state_utils import pc_sets_to_text, sepsets_to_text, text_to_pc_sets, text_to_sepsets

SEPSETS_KEY = "fedcsl-hd-sepsets"     # separating sets in context.state
PC_SETS_KEY = "fedcsl-hd-pc-sets"     # HITON-PC neighbour sets in context.state


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_sepsets(context):
    """Separating sets stored in earlier rounds (empty dict if none yet)."""
    if SEPSETS_KEY not in context.state:
        return {}
    return text_to_sepsets(context.state[SEPSETS_KEY]["sepsets"])


def _save_sepsets(context, sepsets):
    """Store the separating sets for the next rounds."""
    context.state[SEPSETS_KEY] = ConfigRecord({"sepsets": sepsets_to_text(sepsets)})


def _load_pc_sets(context):
    """HITON-PC neighbour sets stored in stage 3 (empty dict if none yet)."""
    if PC_SETS_KEY not in context.state:
        return {}
    return text_to_pc_sets(context.state[PC_SETS_KEY]["pc-sets"])


def _save_pc_sets(context, pc_sets):
    """Store the HITON-PC neighbour sets for the next rounds."""
    context.state[PC_SETS_KEY] = ConfigRecord({"pc-sets": pc_sets_to_text(pc_sets)})


def _to_int_list(array):
    """Array of numbers sent by the server -> list of ints."""
    result = []
    for value in array:
        result.append(int(value))
    return result


def _reply(msg, dataset, client_idx, arrays):
    """Reply with arrays + the metrics the server needs (client-idx, sample count)."""
    metrics = MetricRecord({
        "client-idx": float(client_idx),
        "num-examples": float(dataset.shape[0]),
    })
    content = RecordDict({"arrays": ArrayRecord(arrays), "metrics": metrics})
    return Message(content=content, reply_to=msg)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def train_fedcsl_hd(msg, context, dataset, client_idx):
    """Run the stage the server asks for and reply with the result."""
    config = msg.content["config"]
    stage = str(config["stage"])
    n_vars = int(config["n-vars"])
    arrays = msg.content["arrays"].to_numpy_ndarrays()
    n_levels = dataset.max(axis=0) + 1                   # values per variable, as in the offline version

    if stage == "stage1":
        # Stage 1: cluster this client's variables (PEF partition step)
        k_max = int(config["k-max"])
        labels = pef_cluster(dataset, k_max=k_max)
        print(f"  [Client {client_idx}] stage1: {len(set(labels))} clusters")
        return _reply(msg, dataset, client_idx, [np.array(labels, dtype=np.float32)])

    if stage == "stage2":
        # Stage 2: one PC level, starting from the skeleton the server sent
        level = int(config["level"])
        alpha = float(config["alpha"])
        skeleton = arrays[0].reshape(n_vars, n_vars) > 0.5

        if level == 0:
            sepsets = {}                                 # first level: start fresh
        else:
            sepsets = _load_sepsets(context)

        new_skeleton, sepsets = pc_level(dataset, skeleton, level, n_levels, alpha, sepsets)
        _save_sepsets(context, sepsets)

        print(f"  [Client {client_idx}] stage2 level {level}: {int(new_skeleton.sum() // 2)} edges")
        return _reply(msg, dataset, client_idx, [new_skeleton.astype(np.float32)])

    if stage == "stage3-hiton":
        # Stage 3, part 1: HITON-PC on every candidate over ALL variables
        alpha = float(config["alpha"])
        max_k = int(config["max-k"])
        candidates = _to_int_list(arrays[0])

        pc_sets, hiton_sepsets = client_pc_sets(dataset, candidates, n_levels, alpha, max_k)

        # separating sets: stage 2 ones, overwritten by HITON-PC ones (as in run_stage3)
        sepsets = _load_sepsets(context)
        for pair in hiton_sepsets:
            sepsets[pair] = hiton_sepsets[pair]
        _save_sepsets(context, sepsets)
        _save_pc_sets(context, pc_sets)

        # the server needs the neighbours for the boundary vote: send them as a 0/1 matrix
        pc_matrix = np.zeros((n_vars, n_vars), dtype=np.float32)
        for u in pc_sets:
            for v in pc_sets[u]:
                pc_matrix[u, v] = 1.0

        print(f"  [Client {client_idx}] stage3-hiton: {len(candidates)} candidates")
        return _reply(msg, dataset, client_idx, [pc_matrix])

    if stage == "stage3-skeleton":
        # Stage 3, part 2: stage 2 skeleton + rows of the boundary points
        skeleton = arrays[0].reshape(n_vars, n_vars) > 0.5
        boundary = _to_int_list(arrays[1])
        pc_sets = _load_pc_sets(context)

        global_skeleton = client_global_skeleton(skeleton, boundary, pc_sets)

        print(f"  [Client {client_idx}] stage3-skeleton: {len(boundary)} boundary points")
        return _reply(msg, dataset, client_idx, [global_skeleton.astype(np.float32)])

    if stage == "stage3-conflict":
        # Stage 3, part 3: vote on every conflicting pair with the local separating sets
        skeleton = arrays[0].reshape(n_vars, n_vars) > 0.5
        boundary = _to_int_list(arrays[1])
        pairs = _to_int_list(arrays[2])                  # flat: u1, v1, u2, v2, ...
        pc_sets = _load_pc_sets(context)
        sepsets = _load_sepsets(context)

        votes = []
        for k in range(len(pairs) // 2):
            u = pairs[2 * k]
            v = pairs[2 * k + 1]

            # neighbours: HITON-PC set for boundary points, stage 2 neighbours otherwise
            if u in boundary:
                pc_u = pc_sets[u]
            else:
                pc_u = neighbours(skeleton, u)
            if v in boundary:
                pc_v = pc_sets[v]
            else:
                pc_v = neighbours(skeleton, v)

            if client_conflict_vote(u, v, pc_u, pc_v, sepsets):
                votes.append(1.0)
            else:
                votes.append(0.0)

        print(f"  [Client {client_idx}] stage3-conflict: {len(votes)} conflicting pairs")
        return _reply(msg, dataset, client_idx, [np.array(votes, dtype=np.float32)])

    if stage == "stage4":
        # Stage 4: orient the global skeleton with hill climbing on local data
        global_skeleton = arrays[0].reshape(n_vars, n_vars) > 0.5
        client_dag = client_orient(dataset, global_skeleton)

        print(f"  [Client {client_idx}] stage4: {int(client_dag.sum())} arrows")
        return _reply(msg, dataset, client_idx, [client_dag.astype(np.float32)])

    raise ValueError(f"unknown FedCSL-HD stage: {stage}")
