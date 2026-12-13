"""dc_fncd/server_app.py - DC-FNCD on the server side of Flower.

Called from fedcsl/server_app.py when algorithm = "dc-fncd". The search itself is in
server_search.py; here we only turn requests into Flower rounds:
send to every client, wait for all replies, sort them by client index.

Batch mode (run-config key dc-batch):
  "none"        : plain port, one request per round
  "parallel-c1" : variant C1, phase 1 sends the next CI test of every variable in ONE round
  "parallel-c2" : variant C2, as C1 with marginal tests in the plain direction
(see server_search.py for the details)
Run-config key dc-anm-batch (true / false): variant B, all ANM statistics of phase 2 in one
round and all of phase 3 in one round (same numbers as one round each).
Extras: dc-marginal-cap (variant A, 0 = off) and dc-anm-one-round (variant B'), see
server_search.py.

No Strategy: the number of rounds depends on the test results (hundreds of rounds),
so a plain loop over grid.send_and_receive is simpler.

Output (in output-dir): B_est.txt (learned DAG, B_est[i, j] = 1 means i -> j) and
dc_fncd_result.txt (the printed result block).
"""

import os
import time

import numpy as np
from flwr.app import ConfigRecord, Context, Message, MessageType, RecordDict
from flwr.serverapp import Grid

from dc_fncd.client_app import ANM_ARRAYS, CI_ARRAYS
from dc_fncd.server_search import DCFNCDSearch

BATCH_MODES = ["none", "parallel-c1", "parallel-c2"]


def evaluate(B_true, B_est):
    """SHD (missing, extra or reversed edge = 1 each) and directed-edge F1, TPR, FDR.

    Same definitions as run_dc.py (offline runs), so the numbers can be compared directly.
    """
    p = B_true.shape[0]
    shd = 0
    for i in range(p):
        for j in range(i + 1, p):
            if (B_true[i, j], B_true[j, i]) != (B_est[i, j], B_est[j, i]):
                shd += 1
    tp = fp = fn = 0
    for i in range(p):
        for j in range(p):
            if B_est[i, j] == 1 and B_true[i, j] == 1:
                tp += 1
            elif B_est[i, j] == 1 and B_true[i, j] == 0:
                fp += 1
            elif B_est[i, j] == 0 and B_true[i, j] == 1:
                fn += 1
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    fdr = 1 - precision if tp + fp > 0 else 0.0
    return shd, f1, recall, fdr


def _z_text(var_z):
    """Conditioning set as text: [] -> "", [3, 1] -> "3,1" (order kept)."""
    z_text = ""
    for i in range(len(var_z)):
        if i > 0:
            z_text += ","
        z_text += str(var_z[i])
    return z_text


def run_dc_fncd_server(grid: Grid, context: Context) -> None:
    cfg = context.run_config
    data_dir = str(cfg["data-dir"])
    alpha = float(cfg["dc-alpha"])
    max_k = int(cfg["max-k"])
    n_permutations = int(cfg["n-permutations"])
    batch_mode = str(cfg.get("dc-batch", "none"))
    if batch_mode not in BATCH_MODES:
        raise ValueError(f"[DC-FNCD] dc-batch must be one of {BATCH_MODES}, got '{batch_mode}'")
    anm_batch = cfg.get("dc-anm-batch", False)
    if not isinstance(anm_batch, bool):
        raise ValueError(f"[DC-FNCD] dc-anm-batch must be true or false, got '{anm_batch}'")
    anm_one_round = cfg.get("dc-anm-one-round", False)
    if not isinstance(anm_one_round, bool):
        raise ValueError(f"[DC-FNCD] dc-anm-one-round must be true or false, got '{anm_one_round}'")
    marginal_cap = cfg.get("dc-marginal-cap", 0)
    if isinstance(marginal_cap, bool) or not isinstance(marginal_cap, int):
        raise ValueError(f"[DC-FNCD] dc-marginal-cap must be a whole number (0 = off), got '{marginal_cap}'")

    B_true = np.loadtxt(os.path.join(data_dir, "B_true.txt"), delimiter=",").astype(int)
    n_vars = B_true.shape[0]
    node_ids = list(grid.get_node_ids())
    print(f"[DC-FNCD] data-dir={data_dir} n_vars={n_vars} clients={len(node_ids)} "
          f"alpha={alpha} L={cfg['n-frequencies']} k_nn={cfg['n-neighbors']} B={n_permutations} "
          f"batch={batch_mode} anm-batch={anm_batch} anm-one-round={anm_one_round} "
          f"marginal-cap={marginal_cap}")

    round_counter = [0]

    def send_round(config, n_arrays):
        """One Flower round: send `config` to every client, return the replies sorted by
        client index as (n_samples, list of arrays)."""
        round_counter[0] += 1
        messages = []
        for nid in node_ids:
            content = RecordDict({"config": ConfigRecord(config)})
            messages.append(Message(content=content, message_type=MessageType.TRAIN,
                                    dst_node_id=nid, group_id=str(round_counter[0])))
        replies = list(grid.send_and_receive(messages))

        if len(replies) != len(node_ids):
            raise RuntimeError(f"[DC-FNCD] round {round_counter[0]}: {len(replies)} replies "
                               f"for {len(node_ids)} clients")
        by_client = {}
        for reply in replies:
            if reply.has_error():
                raise RuntimeError(f"[DC-FNCD] round {round_counter[0]}: client error: {reply.error}")
            metrics = reply.content["metrics"]
            arrays = reply.content["arrays"].to_numpy_ndarrays()
            if len(arrays) != n_arrays:
                raise RuntimeError(f"[DC-FNCD] round {round_counter[0]}: {len(arrays)} arrays, "
                                   f"expected {n_arrays}")
            by_client[int(metrics["client-idx"])] = (int(metrics["n-samples"]), arrays)

        # sorted by client index: Guo adds up the clients in the order 0, 1, ..., K-1
        sorted_replies = []
        for client_idx in sorted(by_client.keys()):
            sorted_replies.append(by_client[client_idx])
        return sorted_replies

    def ask_clients(request):
        """One request in one round -> one reply dict per client (sorted by client index)."""
        if request["type"] == "ci":
            config = {"request": "ci", "x": int(request["x"]), "y": int(request["y"]),
                      "z": _z_text(request["z"])}   # text, so an empty Z ("") is no problem
            names = CI_ARRAYS
        else:
            config = {"request": "anm", "cause": int(request["cause"]),
                      "effect": int(request["effect"])}
            names = ANM_ARRAYS

        replies = []
        for (n_samples, arrays) in send_round(config, len(names)):
            one = {"n_samples": n_samples}
            for i in range(len(names)):
                one[names[i]] = arrays[i]
            replies.append(one)
        return replies

    def ask_clients_many(requests):
        """Several requests of ONE type in ONE round -> per request, one reply dict per client.
        CI tests (batch modes) or ANM statistics (dc-anm-batch). `requests` must not be empty."""
        if requests[0]["type"] == "ci":
            xs = []
            ys = []
            zs = []
            for request in requests:
                xs.append(int(request["x"]))
                ys.append(int(request["y"]))
                zs.append(_z_text(request["z"]))
            config = {"request": "ci_batch", "xs": xs, "ys": ys, "zs": zs}
            names = CI_ARRAYS
        else:
            causes = []
            effects = []
            for request in requests:
                causes.append(int(request["cause"]))
                effects.append(int(request["effect"]))
            config = {"request": "anm_batch", "causes": causes, "effects": effects}
            names = ANM_ARRAYS

        client_replies = send_round(config, len(requests) * len(names))
        all_replies = []
        for t in range(len(requests)):
            replies = []
            for (n_samples, arrays) in client_replies:
                one = {"n_samples": n_samples}
                start = t * len(names)              # request t: arrays start .. start + len(names) - 1
                for i in range(len(names)):
                    one[names[i]] = arrays[start + i]
                replies.append(one)
            all_replies.append(replies)
        return all_replies

    t0 = time.time()
    search = DCFNCDSearch(ask_clients, n_vars, alpha, max_k, n_permutations,
                          ask_clients_many=ask_clients_many, batch_mode=batch_mode,
                          anm_batch=anm_batch, marginal_cap=marginal_cap,
                          anm_one_round=anm_one_round)
    B_est = search.run()
    elapsed = time.time() - t0

    shd, f1, tpr, fdr = evaluate(B_true, B_est)
    lines = [
        "=" * 60,
        "  DC-FNCD - Final Results",
        "=" * 60,
        f"  data-dir      = {data_dir}",
        f"  clients       = {len(node_ids)}   variables = {n_vars}",
        f"  batch mode    = {batch_mode}   anm batch = {anm_batch}   anm one round = {anm_one_round}"
        f"   marginal cap = {marginal_cap}",
        f"  true edges    = {int(B_true.sum())}   learned edges = {int(B_est.sum())}",
        f"  SHD           = {shd}",
        f"  F1            = {f1:.4f}",
        f"  TPR           = {tpr:.4f}",
        f"  FDR           = {fdr:.4f}",
        f"  CI tests      = {search.n_ci_tests}",
        f"  rounds        = {search.n_requests}   (phase 1: {search.n_requests_phase1})",
        f"  time          = {elapsed:.1f} s",
        "=" * 60,
    ]
    for line in lines:
        print(line)

    output_dir = str(cfg.get("output-dir", ".")) or "."
    os.makedirs(output_dir, exist_ok=True)
    np.savetxt(os.path.join(output_dir, "B_est.txt"), B_est, fmt="%d", delimiter=",")
    with open(os.path.join(output_dir, "dc_fncd_result.txt"), "w") as f:
        for line in lines:
            f.write(line + "\n")
    print(f"  saved -> {os.path.join(output_dir, 'B_est.txt')}")
