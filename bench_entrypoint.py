#!/usr/bin/env python3
"""FedCSL entry point for Bechmarking-Suite (generic contract).

Bechmarking-Suite knows no FedCSL detail whatsoever: it just invokes this
script with a fixed contract and reads the ``bench_result.json`` it leaves
behind. EVERYTHING FedCSL-specific (the ``flwr run local-simulation``, the
Ray sizing, how the metrics are computed, how SLURM resources are estimated)
lives HERE, not in the orchestrator.

    python bench_entrypoint.py run --exp-json <spec.json> --data-dir <dir> --output-dir <dir>
        -> runs ONE configuration and writes <output-dir>/bench_result.json

    python bench_entrypoint.py resources --exp-json <spec.json> [--data-dir <dir>]
        -> prints {"cpus_per_task", "mem_per_cpu", "time_limit"} (JSON, one line)

It reuses the REAL logic of ``scripts/run_experiments.py`` (the Ray sizing,
``_run_config_str``, ``compute_metrics_from_npy``, ``MetricsDAG``) so the
metrics are identical to a manual FedCSL run. The only difference from
``run_once`` is that here ``output-dir`` is the per-run UNIQUE folder that
bench passes in, not the repo root: that way several concurrent runs (e.g. on
Hydra) don't clobber each other's ``dag_final.npy``.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
# scripts/ is not a package: made importable by path, same as run_experiments.py.
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_experiments as RE  # noqa: E402


# ── spec.json -> FedCSL config translation (hyphen keys) ────────────────────
def _spec_to_config(spec: dict, data_dir: str) -> tuple[dict, int | None]:
    """Return (run-config cfg, max_parallel).

    ``max-parallel-clients`` is NOT a run-config key: it is an invocation
    parameter (number of clients run concurrently), so it is returned separately.
    """
    extra = spec.get("extra") or {}
    cfg = {
        "dataset": spec.get("dataset"),
        "num-clients": spec.get("num_clients"),
        "num-samples": spec.get("num_samples"),
        "partition-scheme": spec.get("partition_scheme"),
        "data-seed": spec.get("data_seed"),
        "graph-seed": spec.get("graph_seed"),
        "data-dir": data_dir,
    }
    if spec.get("dataset") == "simulation":
        if spec.get("num_nodes") is not None:
            cfg["num-nodes"] = spec["num_nodes"]
        if spec.get("graph_degree") is not None:
            cfg["graph-degree"] = spec["graph_degree"]
        if spec.get("noise_scale") is not None:
            cfg["noise-scale"] = spec["noise_scale"]
        if spec.get("w_min") is not None:
            cfg["w-min"] = spec["w_min"]
        if spec.get("w_max") is not None:
            cfg["w-max"] = spec["w_max"]
        cfg["sem-type"] = spec.get("sem_type")
        if "n-bins" in extra:
            cfg["n-bins"] = extra["n-bins"]
        if "discretize-strategy" in extra:
            cfg["discretize-strategy"] = extra["discretize-strategy"]
    if "alpha" in extra:
        cfg["alpha"] = extra["alpha"]
    if "max-k" in extra:
        cfg["max-k"] = extra["max-k"]
    # Algorithm choice + FedCSL-HD settings (default: FedCSL, as in pyproject.toml)
    for key in ("algorithm", "clustering", "min-vars", "k-max", "max-sx", "clusters"):
        if key in extra:
            cfg[key] = extra[key]
    if spec.get("num_rounds"):
        cfg["num-server-rounds"] = spec["num_rounds"]
    max_parallel = extra.get("max-parallel-clients")
    cfg = {k: v for k, v in cfg.items() if v is not None}
    return cfg, (int(max_parallel) if max_parallel else None)


def _write_result(output_dir: str, data: dict) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench_result.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_flwr_isolated(cfg: dict, output_dir: str, max_parallel: int | None, superlink: str | None = None, federation: str | None = None) -> tuple[int, float]:
    """Replica of ``run_experiments.run_once`` but with ``output-dir`` = THIS
    run's unique folder (not the repo root), for concurrent isolation. Reuses
    FedCSL's helpers so the command and the Ray sizing are identical to a
    manual run."""
    _RE = RE
    num_clients = int(cfg.get("num-clients", 5))
    run_cfg = dict(cfg)
    run_cfg["output-dir"] = output_dir.replace("\\", "/")

    # Ray sizing — IDENTICAL to run_once (one concurrent client = one Ray
    # actor = one process).
    try:
        host_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        host_cpus = os.cpu_count() or 1
    host_cpus = max(1, host_cpus)
    want = int(max_parallel) if max_parallel else num_clients
    num_parallel = max(1, min(want, num_clients, host_cpus))
    client_cpus = max(1, host_cpus // num_parallel)
    print(f">>> Ray sizing: host_cpus={host_cpus} num_clients={num_clients} "
          f"num_parallel={num_parallel} client_cpus={client_cpus}")

    fed_cfg = [
        f"num-supernodes={num_clients}",
        f"client-resources-num-cpus={client_cpus}",
        f"init-args-num-cpus={host_cpus}",
        "init-args-num-gpus=0",
    ]
    cmd = _RE._flwr_cmd_prefix() + ["run", "."]
    if superlink:
        cmd.append(superlink)
    cmd.append("--stream")
    if federation:
        cmd += ["--federation", federation]
        
    for item in fed_cfg:
        cmd += ["--federation-config", item]
    cmd += ["--run-config", _RE._run_config_str(run_cfg)]
    print(">>> CMD:", " ".join(cmd))

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["FEDCSL_OUTPUT_DIR"] = output_dir
    py_dir = str(Path(sys.executable).parent)
    env["PATH"] = os.pathsep.join([str(Path(py_dir) / "Scripts"), py_dir, env.get("PATH", "")])

    t0 = time.time()
    exit_code = -1
    proc = None
    try:
        proc = subprocess.Popen(cmd, cwd=str(PROJECT_ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", env=env, bufsize=1)
        assert proc.stdout is not None
        for line in iter(proc.stdout.readline, ""):
            print(line.rstrip("\n"), flush=True)
        proc.wait(timeout=7200)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        if proc is not None:
            proc.kill(); proc.wait()
        return -100, round(time.time() - t0, 2)   # -100 = timeout sentinel
    except Exception as exc:  # noqa: BLE001
        print(f"  [ERROR] {exc}")
        if proc is not None and proc.poll() is None:
            proc.kill()
    return exit_code, round(time.time() - t0, 2)


# ── run ─────────────────────────────────────────────────────────────────────
def cmd_run(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.exp_json).read_text(encoding="utf-8"))

    # FedCSL has no strategies; a spec with strategy != None is not meant for it.
    if spec.get("strategy") is not None:
        msg = f"FedCSL does not use strategies (spec.strategy={spec['strategy']!r})"
        print(f"[bench] SKIP: {msg}")
        _write_result(args.output_dir, {"status": "skipped", "error": msg})
        return 0

    cfg, max_parallel = _spec_to_config(spec, args.data_dir)
    output_dir = str(Path(args.output_dir).resolve())

    if hasattr(RE, "_kill_stale_flower"):
        RE._kill_stale_flower()

    exit_code, elapsed = _run_flwr_isolated(
        cfg, output_dir, max_parallel,
        superlink=spec.get("superlink"),
        federation=spec.get("federation"),
    )

    if exit_code == -100:
        _write_result(args.output_dir, {
            "status": "timeout", "error": "flwr run exceeded the 7200s timeout",
            "runtime_s": elapsed})
        return 1

    metrics = RE.compute_metrics_from_npy(output_dir) or {}
    has_metrics = "shd" in metrics or "f1" in metrics
    if exit_code != 0:
        status, error = "error", f"flwr run exited with code {exit_code}"
    elif not has_metrics:
        status, error = "incomplete", ("ran but produced no metrics "
                                       "(no dag_final.npy / test.npy)")
    else:
        status, error = "OK", None

    _write_result(args.output_dir, {
        "status": status, "error": error,
        "shd": metrics.get("shd"), "tpr": metrics.get("tpr"),
        "fdr": metrics.get("fdr"), "fpr": metrics.get("fpr"),
        "f1": metrics.get("f1"), "is_dag": metrics.get("is_dag"),
        "runtime_s": elapsed,
        "extra": {
            "gscore": metrics.get("gscore"), "precision": metrics.get("precision"),
            "recall": metrics.get("recall"), "tp": metrics.get("tp"),
            "fp": metrics.get("fp"), "fn": metrics.get("fn"),
            "num_nodes": metrics.get("num_nodes"),
            "max_parallel_clients": max_parallel,
            "algorithm": cfg.get("algorithm", "fedcsl"),
        },
    })
    print(f"[bench] {status}  algorithm={cfg.get('algorithm', 'fedcsl')}  SHD={metrics.get('shd','?')}  F1={metrics.get('f1','?')}  ({elapsed}s)")
    return 0 if status in ("OK", "incomplete") else 1


# ── resources ───────────────────────────────────────────────────────────────
def cmd_resources(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.exp_json).read_text(encoding="utf-8"))
    extra = spec.get("extra") or {}
    num_clients = int(spec.get("num_clients") or 5)
    num_samples = int(spec.get("num_samples") or 6000)
    num_rounds = max(1, int(spec.get("num_rounds") or 2))   # FedCSL: 2 rounds by default

    num_nodes = _graph_size(args.data_dir, spec.get("num_nodes"))

    # Number of clients run concurrently -- that's what decides the cpus
    # (1 concurrent client = 1 process = 1 cpu), not num_clients on its own.
    # NOTE: the memory/time formula below was calibrated for the old MATLAB
    # version and is kept as a (generous) estimate; not re-tuned for Python.
    engines = int(extra.get("max-parallel-clients") or num_clients)
    cpus = _clamp(engines, 2, 16)
    mem_gb = (3 + num_nodes / 12 + num_samples / 1500) * 1.4   # +40% margin
    parallel_factor = max(1, min(engines, num_clients))
    per_round_min = 0.5 * (1 + num_nodes / 10) * (1 + num_samples / 1500) / parallel_factor
    minutes = (3 + per_round_min * num_rounds) * 1.5           # +3 = start-up; +50% margin
    print(json.dumps({
        "cpus_per_task": int(cpus),
        "mem_per_cpu": f"{int(math.ceil(_clamp(mem_gb, 2, 8)))}G",
        "time_limit": _fmt_time(minutes),
    }))
    return 0


def _graph_size(data_dir: str | None, fallback) -> int:
    if data_dir:
        try:
            import numpy as np
            b = Path(data_dir) / "B_true.npy"
            if b.exists():
                return int(np.load(b).shape[0])
        except Exception:
            pass
    try:
        return int(fallback)
    except (TypeError, ValueError):
        return 20


def _clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def _fmt_time(minutes: float) -> str:
    minutes = max(5.0, math.ceil(max(5.0, minutes) / 5.0) * 5.0)
    h, m = divmod(int(minutes), 60)
    return f"{h:02d}:{m:02d}:00"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="FedCSL <-> Bechmarking-Suite")
    sub = p.add_subparsers(dest="command", required=True)

    pr = sub.add_parser("run")
    pr.add_argument("--exp-json", required=True)
    pr.add_argument("--data-dir", required=True)
    pr.add_argument("--output-dir", required=True)
    pr.set_defaults(func=cmd_run)

    pe = sub.add_parser("resources")
    pe.add_argument("--exp-json", required=True)
    pe.add_argument("--data-dir", default=None)
    pe.set_defaults(func=cmd_resources)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
