"""Synthetic data generator for the DC-FNCD paper experiments.

Follows Appendix B of Guo et al., "Federated Nonlinear Causal Discovery via
Divide-and-Conquer Learning" (KDD 2026). Guo's repo has no generator, so this
is written from the paper's description.

Two settings:
- iid:    all clients share one GP model (one GP draw on the pooled samples,
          then split over the clients).
- noniid: every client gets its own mechanism (MLP, GP, MIM or GP-additive)
          and its own noise scale (0.8 or 1.0); the graph is shared.

Output (same format as Guo's example data):
    <out>/client_0.txt ... client_{K-1}.txt   comma-separated, n_k x d
    <out>/B_true.txt                           d x d, B[i, j] = 1 means i -> j
    <out>/metadata.json

Example:
    python -m dc_fncd.generate --setting iid --d 20 --K 10 --seed 108 --out data/dc_fncd/iid_d20_K10_seed108
"""
import argparse
import json
import os

import networkx as nx
import numpy as np
import scipy.linalg


# ---------------------------------------------------------------------------
# Graph
# ---------------------------------------------------------------------------

def make_er_dag(d, rng):
    """ER DAG with on average 2d edges (Appendix B).

    Edge probability p = 2|E| / d^2 with |E| = 2d. Undirected ER graph,
    then a random node order; keeping only the lower triangle makes it acyclic.
    """
    n_edges = 2 * d
    p_edge = 2 * n_edges / (d * d)
    graph = nx.erdos_renyi_graph(d, p_edge, seed=int(rng.integers(0, 2**31 - 1)))
    undirected = nx.to_numpy_array(graph, dtype=int)

    # Random order: node order[0] comes first, so edges only go from earlier to later nodes
    order = rng.permutation(d)
    position = np.zeros(d, dtype=int)
    for pos in range(d):
        position[order[pos]] = pos

    B = np.zeros((d, d), dtype=int)
    for i in range(d):
        for j in range(d):
            if undirected[i, j] == 1 and position[i] < position[j]:
                B[i, j] = 1  # i -> j
    return B, order


def parents_of(B, j):
    parents = []
    for i in range(B.shape[0]):
        if B[i, j] == 1:
            parents.append(i)
    return parents


# ---------------------------------------------------------------------------
# Mechanisms (Appendix B)
# ---------------------------------------------------------------------------

def sample_weights(shape, rng):
    """Uniform in [0.5, 2.0] with a random sign, i.e. U[±0.5, ±2.0]."""
    magnitude = rng.uniform(0.5, 2.0, size=shape)
    sign = rng.choice([-1.0, 1.0], size=shape)
    return magnitude * sign


def gp_sample(X, rng, length_scale=1.0, output_scale=1.0):
    """One draw f(X) from a GP prior with RBF kernel, via Cholesky.

    X has shape (n, m). Returns a vector of length n.
    Note: builds an n x n kernel matrix, so memory grows with n squared.
    """
    # Squared distances, built in place in one n x n matrix to save memory
    sq_norms = np.sum(X * X, axis=1)
    K = X @ X.T
    K *= -2.0
    K += sq_norms[:, None]
    K += sq_norms[None, :]
    np.maximum(K, 0.0, out=K)
    # RBF kernel: output_scale * exp(-dist^2 / (2 * length_scale^2))
    K *= -1.0 / (2.0 * length_scale ** 2)
    np.exp(K, out=K)
    K *= output_scale
    K[np.diag_indices_from(K)] += 1e-6  # small jitter so Cholesky works
    # overwrite_a=True: Cholesky in place, so no second n x n matrix
    L = scipy.linalg.cholesky(K, lower=True, overwrite_a=True, check_finite=False)
    return L @ rng.standard_normal(X.shape[0])


def mlp_mechanism(X_pa, rng):
    """sigmoid(X_pa W1) w2, hidden size 100, weights U[±0.5, ±2.0]."""
    W1 = sample_weights((X_pa.shape[1], 100), rng)
    w2 = sample_weights(100, rng)
    hidden = 1.0 / (1.0 + np.exp(-(X_pa @ W1)))
    return hidden @ w2


def mim_mechanism(X_pa, rng):
    """tanh(X w1) + cos(X w2) + sin(X w3).

    The paper does not say how w1, w2, w3 are drawn; we use U[±0.5, ±2.0] like the MLP.
    """
    m = X_pa.shape[1]
    w1 = sample_weights(m, rng)
    w2 = sample_weights(m, rng)
    w3 = sample_weights(m, rng)
    return np.tanh(X_pa @ w1) + np.cos(X_pa @ w2) + np.sin(X_pa @ w3)


def gp_additive_mechanism(X_pa, rng):
    """Sum of one independent 1D GP draw per parent."""
    total = np.zeros(X_pa.shape[0])
    for col in range(X_pa.shape[1]):
        total = total + gp_sample(X_pa[:, [col]], rng)
    return total


def apply_mechanism(kind, X_pa, rng):
    if kind == "gp":
        return gp_sample(X_pa, rng)
    if kind == "mlp":
        return mlp_mechanism(X_pa, rng)
    if kind == "mim":
        return mim_mechanism(X_pa, rng)
    if kind == "gp-additive":
        return gp_additive_mechanism(X_pa, rng)
    raise ValueError(f"unknown mechanism: {kind}")


def simulate(B, order, n, kind, noise_scale, rng):
    """Generate n samples from the DAG B, visiting nodes in causal order."""
    d = B.shape[0]
    X = np.zeros((n, d))
    for j in order:
        noise = noise_scale * rng.standard_normal(n)
        parents = parents_of(B, j)
        if len(parents) == 0:
            X[:, j] = noise  # root node: only noise
        else:
            X_pa = X[:, parents]
            X[:, j] = apply_mechanism(kind, X_pa, rng) + noise
    return X


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def generate(setting, d, K, seed, n_min=500, n_max=600):
    """Return (list of client arrays, B_true, metadata)."""
    rng = np.random.default_rng(seed)
    B, order = make_er_dag(d, rng)

    # Samples per client: uniform integers in [500, 600]
    sizes = []
    for k in range(K):
        sizes.append(int(rng.integers(n_min, n_max + 1)))

    clients = []
    mechanisms = []
    noise_scales = []

    if setting == "iid":
        # One shared GP model: simulate all samples together, then split
        total = sum(sizes)
        X_all = simulate(B, order, total, "gp", 1.0, rng)
        start = 0
        for k in range(K):
            clients.append(X_all[start:start + sizes[k]])
            start = start + sizes[k]
            mechanisms.append("gp")
            noise_scales.append(1.0)

    elif setting == "noniid":
        # Every client: own mechanism type and noise scale, same graph
        for k in range(K):
            kind = str(rng.choice(["mlp", "gp", "mim", "gp-additive"]))
            noise_scale = float(rng.choice([0.8, 1.0]))
            clients.append(simulate(B, order, sizes[k], kind, noise_scale, rng))
            mechanisms.append(kind)
            noise_scales.append(noise_scale)

    else:
        raise ValueError(f"unknown setting: {setting}")

    metadata = {
        "setting": setting,
        "graph_type": "er",
        "n_nodes": d,
        "n_edges": int(B.sum()),
        "num_client": K,
        "seed": seed,
        "samples_per_client": sizes,
        "total_samples": sum(sizes),
        "mechanisms": mechanisms,
        "noise_scales": noise_scales,
    }
    return clients, B, metadata


def save(out_dir, clients, B, metadata):
    os.makedirs(out_dir, exist_ok=True)
    for k in range(len(clients)):
        np.savetxt(os.path.join(out_dir, f"client_{k}.txt"), clients[k], delimiter=",", fmt="%.8f")
    np.savetxt(os.path.join(out_dir, "B_true.txt"), B, delimiter=",", fmt="%d")
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="Generate DC-FNCD paper data (Appendix B).")
    parser.add_argument("--setting", choices=["iid", "noniid"], default="iid")
    parser.add_argument("--d", type=int, required=True, help="number of variables")
    parser.add_argument("--K", type=int, required=True, help="number of clients")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", required=True, help="output folder")
    args = parser.parse_args()

    clients, B, metadata = generate(args.setting, args.d, args.K, args.seed)
    save(args.out, clients, B, metadata)
    print(f"saved {args.K} clients, {metadata['n_edges']} edges, "
          f"{metadata['total_samples']} samples to {args.out}")


if __name__ == "__main__":
    main()
