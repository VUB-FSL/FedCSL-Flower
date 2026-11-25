"""dc_fncd/server_app.py - DC-FNCD on the server side of Flower.

Called from fedcsl/server_app.py when algorithm = "dc-fncd". The search itself is in
server_search.py; here we only turn each request into one Flower round:
send the request to every client, wait for all replies, sort them by client index.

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


def run_dc_fncd_server(grid: Grid, context: Context) -> None:
    cfg = context.run_config
    data_dir = str(cfg["data-dir"])
    alpha = float(cfg["dc-alpha"])
    max_k = int(cfg["max-k"])
    n_permutations = int(cfg["n-permutations"])

    B_true = np.loadtxt(os.path.join(data_dir, "B_true.txt"), delimiter=",").astype(int)
    n_vars = B_true.shape[0]
    node_ids = list(grid.get_node_ids())
    print(f"[DC-FNCD] data-dir={data_dir} n_vars={n_vars} clients={len(node_ids)} "
          f"alpha={alpha} L={cfg['n-frequencies']} k_nn={cfg['n-neighbors']} B={n_permutations}")

    round_counter = [0]

    def ask_clients(request):
        """One Flower round: send `request` to every client, return the replies sorted by client index."""
        round_counter[0] += 1
        config = {"request": request["type"]}
        if request["type"] == "ci":
            config["x"] = int(request["x"])
            config["y"] = int(request["y"])
            z_text = ""
            for i in range(len(request["z"])):
                if i > 0:
                    z_text += ","
                z_text += str(request["z"][i])
            config["z"] = z_text          # text, so an empty Z ("") is no problem
            names = CI_ARRAYS
        else:
            config["cause"] = int(request["cause"])
            config["effect"] = int(request["effect"])
            names = ANM_ARRAYS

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
            one = {"n_samples": int(metrics["n-samples"])}
            for i in range(len(names)):
                one[names[i]] = arrays[i]
            by_client[int(metrics["client-idx"])] = one

        # sorted by client index: Guo adds up the clients in the order 0, 1, ..., K-1
        sorted_replies = []
        for client_idx in sorted(by_client.keys()):
            sorted_replies.append(by_client[client_idx])
        return sorted_replies

    t0 = time.time()
    search = DCFNCDSearch(ask_clients, n_vars, alpha, max_k, n_permutations)
    B_est = search.run()
    elapsed = time.time() - t0

    shd, f1, tpr, fdr = evaluate(B_true, B_est)
    lines = [
        "=" * 60,
        "  DC-FNCD - Final Results",
        "=" * 60,
        f"  data-dir      = {data_dir}",
        f"  clients       = {len(node_ids)}   variables = {n_vars}",
        f"  true edges    = {int(B_true.sum())}   learned edges = {int(B_est.sum())}",
        f"  SHD           = {shd}",
        f"  F1            = {f1:.4f}",
        f"  TPR           = {tpr:.4f}",
        f"  FDR           = {fdr:.4f}",
        f"  CI tests      = {search.n_ci_tests}",
        f"  rounds        = {search.n_requests}",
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
