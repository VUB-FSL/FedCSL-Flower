#!/usr/bin/env python3
"""Punto de entrada de FedCSL para Bechmarking-Suite (contrato genérico).

Bechmarking-Suite no conoce ningún detalle de FedCSL: sólo invoca este script
con un contrato fijo y lee el ``bench_result.json`` que deja. TODO lo específico
de FedCSL (el ``flwr run local-simulation``, el dimensionamiento del pool de
motores MATLAB, cómo se calculan las métricas, cómo estimar recursos SLURM) vive
AQUÍ, no en el orquestador.

    python bench_entrypoint.py run --exp-json <spec.json> --data-dir <dir> --output-dir <dir>
        -> corre UNA configuración y escribe <output-dir>/bench_result.json

    python bench_entrypoint.py resources --exp-json <spec.json> [--data-dir <dir>]
        -> imprime {"cpus_per_task", "mem_per_cpu", "time_limit"} (JSON, una línea)

Reutiliza la lógica REAL de ``scripts/run_experiments.py`` (el dimensionamiento
de Ray, ``_run_config_str``, ``compute_metrics_from_npy``, ``MetricsDAG``) para
que las métricas sean idénticas a las de una corrida manual de FedCSL. La única
diferencia con ``run_once`` es que aquí el ``output-dir`` es la carpeta ÚNICA por
corrida que pasa bench, no la raíz del repo: así varias corridas concurrentes
(p.ej. en Hydra) no se pisan los ``dag_final.npy`` entre sí.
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
# scripts/ no es un paquete: se hace importable por ruta, igual que run_experiments.py.
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import run_experiments as RE  # noqa: E402


# ── traducción spec.json -> config de FedCSL (claves con guion) ─────────────
def _spec_to_config(spec: dict, data_dir: str) -> tuple[dict, int | None, str | None]:
    """Devuelve (cfg run-config, max_parallel, matlab_roots).

    ``max-parallel-clients`` y ``matlab-roots`` NO son claves de run-config: son
    parámetros de invocación (nº de motores MATLAB concurrentes / instalaciones),
    así que se devuelven aparte.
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
        cfg["sem-type"] = spec.get("sem_type")
        if "n-bins" in extra:
            cfg["n-bins"] = extra["n-bins"]
    if "alpha" in extra:
        cfg["alpha"] = extra["alpha"]
    if "max-k" in extra:
        cfg["max-k"] = extra["max-k"]
    if spec.get("num_rounds"):
        cfg["num-server-rounds"] = spec["num_rounds"]
    matlab_roots = extra.get("matlab-roots")
    if matlab_roots:
        cfg["matlab-roots"] = matlab_roots
    max_parallel = extra.get("max-parallel-clients")
    cfg = {k: v for k, v in cfg.items() if v is not None}
    return cfg, (int(max_parallel) if max_parallel else None), matlab_roots


def _write_result(output_dir: str, data: dict) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "bench_result.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _run_flwr_isolated(cfg: dict, output_dir: str, max_parallel: int | None) -> tuple[int, float]:
    """Réplica de ``run_experiments.run_once`` pero con ``output-dir`` = la
    carpeta única de ESTA corrida (no la raíz del repo), para aislamiento
    concurrente. Reutiliza los helpers de FedCSL para que el comando y el
    dimensionamiento de Ray/MATLAB sean idénticos a una corrida manual."""
    _RE = RE
    num_clients = int(cfg.get("num-clients", 5))
    run_cfg = dict(cfg)
    run_cfg["output-dir"] = output_dir.replace("\\", "/")

    # Dimensionamiento Ray/MATLAB — IDÉNTICO a run_once (un cliente concurrente =
    # un actor Ray = un proceso = un motor MATLAB = un asiento de licencia).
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
    cmd = _RE._flwr_cmd_prefix() + ["run", ".", "local-simulation", "--stream"]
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

    # FedCSL no tiene estrategias; un spec con strategy != None no es para él.
    if spec.get("strategy") is not None:
        msg = f"FedCSL no usa estrategias (spec.strategy={spec['strategy']!r})"
        print(f"[bench] SKIP: {msg}")
        _write_result(args.output_dir, {"status": "skipped", "error": msg})
        return 0

    # MATLAB disponible? (mismo chequeo que run_once).
    issue = RE._matlab_engine_issue() if hasattr(RE, "_matlab_engine_issue") else None
    if issue:
        print(f"[bench] ERROR: {issue}")
        _write_result(args.output_dir, {"status": "error", "error": issue})
        return 1

    cfg, max_parallel, _ = _spec_to_config(spec, args.data_dir)
    output_dir = str(Path(args.output_dir).resolve())

    if hasattr(RE, "_kill_stale_flower"):
        RE._kill_stale_flower()

    exit_code, elapsed = _run_flwr_isolated(cfg, output_dir, max_parallel)

    if exit_code == -100:
        _write_result(args.output_dir, {
            "status": "timeout", "error": "flwr run superó el timeout de 7200s",
            "runtime_s": elapsed})
        return 1

    metrics = RE.compute_metrics_from_npy(output_dir) or {}
    has_metrics = "shd" in metrics or "f1" in metrics
    if exit_code != 0:
        status, error = "error", f"flwr run salió con código {exit_code}"
    elif not has_metrics:
        status, error = "incomplete", ("corrió pero sin métricas "
                                       "(no produjo dag_final.npy / test.npy)")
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
        },
    })
    print(f"[bench] {status}  SHD={metrics.get('shd','?')}  F1={metrics.get('f1','?')}  ({elapsed}s)")
    return 0 if status in ("OK", "incomplete") else 1


# ── resources ───────────────────────────────────────────────────────────────
def cmd_resources(args: argparse.Namespace) -> int:
    spec = json.loads(Path(args.exp_json).read_text(encoding="utf-8"))
    extra = spec.get("extra") or {}
    num_clients = int(spec.get("num_clients") or 5)
    num_samples = int(spec.get("num_samples") or 6000)
    num_rounds = max(1, int(spec.get("num_rounds") or 2))   # FedCSL: 2 rondas por defecto

    num_nodes = _graph_size(args.data_dir, spec.get("num_nodes"))

    # nº de motores/asientos MATLAB concurrentes -- eso decide los cpus (1 motor =
    # 1 proceso = 1 cpu), no num_clients a secas. Antes vivía en el FedCSLAdapter.
    engines = int(extra.get("max-parallel-clients") or num_clients)
    cpus = _clamp(engines, 2, 16)
    mem_gb = (3 + num_nodes / 12 + num_samples / 1500) * 1.4   # MATLAB pesa en RAM; +40%
    parallel_factor = max(1, min(engines, num_clients))
    per_round_min = 0.5 * (1 + num_nodes / 10) * (1 + num_samples / 1500) / parallel_factor
    minutes = (3 + per_round_min * num_rounds) * 1.5           # +3 = arranque del engine; +50%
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
