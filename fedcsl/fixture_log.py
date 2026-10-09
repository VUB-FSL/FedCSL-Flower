"""fedcsl/fixture_log.py — save MATLAB inputs/outputs as reference fixtures.

Used to build the baseline that the Python port of FedCSL is tested against.
Does nothing unless the environment variable FEDCSL_FIXTURE_DIR is set, so it
can stay in the code without affecting normal runs.

Files written (one per client per round):
    round1_client{k}.npz : dataset (base-1), alpha, max_k, cn_mask,
                           pvals (n_vars x n_vars-1), weight
    round2_client{k}.npz : dataset (base-1), skeleton, A_k
"""

import os

import numpy as np


def fixture_dir() -> str | None:
    """Return the output folder, or None when logging is switched off."""
    return os.environ.get("FEDCSL_FIXTURE_DIR") or None


def save(server_round: int, client_idx: int, **arrays) -> None:
    """Save the given arrays to round{r}_client{k}.npz in the fixture folder."""
    out_dir = fixture_dir()
    if out_dir is None:
        return
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"round{server_round}_client{client_idx}.npz")
    np.savez(path, **{name: np.asarray(value) for name, value in arrays.items()})
    print(f"  [Client {client_idx}] fixture saved: {path}")
