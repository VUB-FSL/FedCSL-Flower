"""dc_fncd/client_app.py - DC-FNCD on the client side of Flower.

Called from fedcsl/client_app.py when algorithm = "dc-fncd". Each message from the
server is one request; the client answers with its local CF averages (client_stats.py).
Its data never leaves the client.

Request types:
  "ci"       : one CI test (plain mode)
  "anm"      : one ANM statistic
  "ci_batch" : several CI tests in one round (batch modes "parallel-c1" / "parallel-c2",
               and dc-marginal-cap > 0).
               The tests are answered one after the other IN THE ORDER SENT, so the
               residual cache of this client changes in a fixed order.
  "anm_batch": several ANM statistics in one round (dc-anm-batch = true), answered in order.

The client keeps its data, frequencies and residual cache between rounds in a
module-level dict (same idea as FedCSL's _data_cache), one entry per client and run.
"""

import os

import numpy as np
from flwr.app import ArrayRecord, Context, Message, MetricRecord, RecordDict

from dc_fncd.client_stats import anm_statistics, ci_statistics, make_client_state

# Order of the arrays in a reply (the server reads them in the same order).
# For "ci_batch" the reply holds these 8 arrays for test 1, then for test 2, ...
# For "anm_batch" the same with the 6 ANM arrays.
CI_ARRAYS = ["phi_x_real", "phi_x_imag", "phi_y_real", "phi_y_imag",
             "phi_xy_real", "phi_xy_imag", "perm_xy_real", "perm_xy_imag"]
ANM_ARRAYS = ["phi_res_real", "phi_res_imag", "phi_cause_real", "phi_cause_imag",
              "phi_joint_real", "phi_joint_imag"]

_client_states: dict = {}


def _get_state(context: Context, client_idx: int) -> dict:
    """This client's state; loaded once per run (data + frequencies + residual cache)."""
    cfg = context.run_config
    data_dir = str(cfg["data-dir"])
    key = (context.run_id, client_idx, data_dir)
    if key not in _client_states:
        path = os.path.join(data_dir, f"client_{client_idx}.txt")
        data = np.loadtxt(path, delimiter=",")
        _client_states[key] = make_client_state(
            data,
            n_frequencies=int(cfg["n-frequencies"]),
            n_neighbors=int(cfg["n-neighbors"]),
            random_state=int(cfg["random-state"]),
        )
    return _client_states[key]


def _parse_z(z_text: str) -> list:
    """Conditioning set sent as text: "" -> [], "3,1" -> [3, 1] (order kept)."""
    if z_text == "":
        return []
    z = []
    for part in z_text.split(","):
        z.append(int(part))
    return z


def train_dc_fncd(msg: Message, context: Context) -> Message:
    """Answer one DC-FNCD request from the server."""
    cfg = context.run_config
    client_idx = int(context.node_config["partition-id"])
    state = _get_state(context, client_idx)
    n_permutations = int(cfg["n-permutations"])
    perm_seed = int(cfg["random-state"]) + client_idx

    config = msg.content["config"]
    request = str(config["request"])

    arrays = []
    if request == "ci":
        reply = ci_statistics(
            state,
            var_x=int(config["x"]),
            var_y=int(config["y"]),
            var_z=_parse_z(str(config["z"])),
            n_permutations=n_permutations,
            perm_seed=perm_seed,
        )
        for name in CI_ARRAYS:
            arrays.append(reply[name])
    elif request == "anm":
        reply = anm_statistics(state, cause=int(config["cause"]), effect=int(config["effect"]))
        for name in ANM_ARRAYS:
            arrays.append(reply[name])
    elif request == "ci_batch":
        xs = list(config["xs"])
        ys = list(config["ys"])
        zs = list(config["zs"])
        for i in range(len(xs)):
            reply = ci_statistics(
                state,
                var_x=int(xs[i]),
                var_y=int(ys[i]),
                var_z=_parse_z(str(zs[i])),
                n_permutations=n_permutations,
                perm_seed=perm_seed,
            )
            for name in CI_ARRAYS:
                arrays.append(reply[name])
    elif request == "anm_batch":
        causes = list(config["causes"])
        effects = list(config["effects"])
        for i in range(len(causes)):
            reply = anm_statistics(state, cause=int(causes[i]), effect=int(effects[i]))
            for name in ANM_ARRAYS:
                arrays.append(reply[name])
    else:
        raise ValueError(f"unknown DC-FNCD request: {request}")

    metrics = MetricRecord({
        "client-idx": float(client_idx),   # the server sorts the replies by this
        "n-samples": float(reply["n_samples"]),   # same for every test (this client's samples); batches are never empty
    })
    content = RecordDict({"arrays": ArrayRecord(arrays), "metrics": metrics})
    return Message(content=content, reply_to=msg)
