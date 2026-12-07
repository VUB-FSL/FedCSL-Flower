"""fedcsl/config.py — Single source of truth for FedCSL defaults.

Mirrors the role of ``fedag/config.py`` but is much smaller: FedCSL has no
Augmented-Lagrangian machinery, no learning rate, no thresholds — it is a
direct two-round algorithm (HITON-PC neighbour learning + hill-climbing
orientation). The keys here are the *data / partition / discretisation* knobs
shared with FedDAG plus the two FedCSL hyperparameters (``alpha``, ``max-k``).

``pyproject.toml`` ([tool.flwr.app.config]) remains a convenience override
layer: any value it defines wins at runtime because Flower delivers it through
``context.run_config``.

Key convention: hyphen-separated (``num-clients``), matching pyproject.toml and
``--run-config``.
"""

from __future__ import annotations

# ── Global defaults ──────────────────────────────────────────────────────────
GLOBAL_DEFAULTS: dict = {
    # Dataset and DAG (same source of truth as FedDAG → honest comparison)
    "dataset":         "simulation", # simulation | child | sachs | alarm | custom
    "num-nodes":       10,           # only used when dataset == "simulation"
    "graph-degree":    1.0,
    "graph-seed":      42,
    "sem-type":        "linear",     # simulation SEM: linear | mlp | mim | gp | gp-add | quadratic
    "nonlinear-type":  "mlp",
    "noise-scale":     1.0,
    "w-min":           0.5,
    "w-max":           2.0,
    "data-seed":       2022,
    # Federated partition — shared with FedDAG so both see the SAME split
    "num-clients":     5,
    "num-samples":     6000,         # per-client AVERAGE; total = num-samples * num-clients
    "partition-scheme": "unequal",   # "unequal" = split_dataset.m (paper Eq. 11) | "equal"
    # Discretisation (simulation only; benchmarks are already categorical)
    "n-bins":          2,            # number of categories per variable
    "discretize-strategy": "quantile",  # quantile | uniform | kmeans (sklearn KBinsDiscretizer)
    # FedCSL algorithm
    "alpha":           0.01,         # significance level for the G^2 CI test
    "max-k":           3,            # max conditioning-set size in HITON-PC
    "num-server-rounds": 2,          # FedCSL is always 2 rounds
    # Algorithm choice + FedCSL-HD settings (same values as pyproject.toml)
    "algorithm":       "fedcsl",     # fedcsl | fedcsl-hd
    "clustering":      "auto",       # FedCSL-HD: auto | pef | none
    "min-vars":        25,           # FedCSL-HD: "auto" clusters only above this
    "k-max":           20,           # FedCSL-HD: max number of clusters (PEF)
    "max-sx":          3,            # FedCSL-HD: last PC level in stage 2
    # Output / bookkeeping
    "output-dir":      ".",          # overridden by run_experiments.py with an absolute path
    "machine":         "PC",         # sub-folder under results/ and models/
}


def resolve_run_config(run_config) -> dict:
    """Merge ``context.run_config`` over the canonical defaults.

    Returns a plain dict where every known key is present:
    run_config > GLOBAL_DEFAULTS.

    Empty strings and ``None`` in run_config are treated as "not set" so a
    blank CSV cell can never silently override a real default.
    """
    raw = {k: run_config[k] for k in run_config}
    merged = dict(GLOBAL_DEFAULTS)
    merged.update({k: v for k, v in raw.items() if v is not None and v != ""})
    return merged
