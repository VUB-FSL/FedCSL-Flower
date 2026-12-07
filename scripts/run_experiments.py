"""scripts/run_experiments.py — FedCSL experiment runner (slim).

Mirrors FedDAG's runner but much smaller: FedCSL has no Augmented-Lagrangian /
SEM-optimisation knobs, so the config and CSV columns are a direct subset.

What it does:
    1. Launches `flwr run` for a given config (output-dir -> an absolute path so the
         server saves dag_final.npy / test.npy there; num-supernodes = num-clients).
  2. Computes metrics from the saved .npy via MetricsDAG (same metric as FedDAG).
  3. Assigns auto exp_id / model_id, writes results/<machine>/{experiments,results}.csv
     and moves the .npy into models/<machine>/dag_<id>.npy / test_<id>.npy.
  4. Optionally renders the visualisation (scripts/visualize_dag.py).

Run:
    python scripts/run_experiments.py                      # interactive menu
    python scripts/run_experiments.py --dataset child --num-clients 5 --visualize
    python scripts/run_experiments.py --algorithm fedcsl-hd --dataset alarm --num-clients 8
    python scripts/run_experiments.py --batch 1-5          # run exp ids from experiments.csv
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_DIR)

from fedcsl.config import GLOBAL_DEFAULTS
from fedcsl.evaluation import MetricsDAG
from fedcsl.metrics import is_dag as is_dag_matrix

# CSV columns (hyphen config keys → underscore CSV columns).
EXPERIMENTS_COLUMNS = [
    "exp_id", "dataset", "num_nodes", "num_clients", "num_samples",
    "partition_scheme", "sem_type", "n_bins", "data_seed", "graph_seed",
    "alpha", "max_k", "num_rounds", "data_dir",
    "algorithm", "clustering", "min_vars", "k_max", "max_sx",
]
RESULTS_COLUMNS = [
    "model_id", "exp_id", "timestamp",
    "dataset", "num_nodes", "num_clients", "num_samples", "partition_scheme",
    "alpha", "max_k", "data_seed",
    "is_dag", "shd", "tpr", "fdr", "fpr", "f1", "gscore",
    "precision", "recall", "tp", "fp", "fn", "n_edges_skeleton", "elapsed_s",
    "algorithm",
]
# Timing breakdown ("F1" lap times), one row per run — separate file so it
# never touches the existing results.csv schema above.
TIMING_SUMMARY_COLUMNS = [
    "model_id", "exp_id", "timestamp", "dataset", "machine", "num_clients",
    "round1_wall_s", "round2_wall_s", "train_elapsed_s", "results_time_s",
    "total_server_s", "outer_elapsed_s",
]

# config key (hyphen) → CSV column (underscore)
_KEYMAP = {
    "dataset": "dataset", "num-nodes": "num_nodes", "num-clients": "num_clients",
    "num-samples": "num_samples", "partition-scheme": "partition_scheme",
    "sem-type": "sem_type", "n-bins": "n_bins", "data-seed": "data_seed",
    "graph-seed": "graph_seed", "alpha": "alpha", "max-k": "max_k",
    "num-server-rounds": "num_rounds",
    # data-dir: lets --batch mode (CSV) propagate the pre-generated scenario,
    # just like the --data-dir flag already does for a one-off run (Bechmarking-Suite).
    "data-dir": "data_dir",
    # algorithm choice + FedCSL-HD settings
    "algorithm": "algorithm", "clustering": "clustering", "min-vars": "min_vars",
    "k-max": "k_max", "max-sx": "max_sx",
}


# ── paths ────────────────────────────────────────────────────────────────────
def _results_dir(machine: str) -> Path:
    p = Path(PROJECT_DIR) / "results" / machine
    p.mkdir(parents=True, exist_ok=True)
    return p


def _models_dir(machine: str) -> Path:
    p = Path(PROJECT_DIR) / "models" / machine
    p.mkdir(parents=True, exist_ok=True)
    return p


# ── metrics from npy (no flwr needed — unit-testable) ────────────────────────
def compute_metrics_from_npy(output_dir: str) -> dict:
    """Compute metrics from dag_final.npy + test.npy with MetricsDAG."""
    dag_p = Path(output_dir) / "dag_final.npy"
    b_p   = Path(output_dir) / "test.npy"
    if not dag_p.exists() or not b_p.exists():
        return {}
    dag    = np.load(dag_p).astype(float)
    B_true = np.load(b_p).astype(float)
    B_est      = (np.abs(dag) > 0).astype(float)
    B_true_bin = (np.abs(B_true) > 0).astype(float)
    tp = int(np.sum((B_est == 1) & (B_true_bin == 1)))
    fp = int(np.sum((B_est == 1) & (B_true_bin == 0)))
    fn = int(np.sum((B_est == 0) & (B_true_bin == 1)))
    m = MetricsDAG(B_est.copy(), B_true_bin.copy()).metrics
    return {
        "num_nodes": int(B_est.shape[0]),
        "is_dag": is_dag_matrix(B_est),
        "shd": int(m["shd"]), "tpr": m["tpr"], "fdr": m["fdr"], "fpr": m["fpr"],
        "f1": m["F1"], "gscore": m["gscore"],
        "precision": m["precision"], "recall": m["recall"],
        "tp": tp, "fp": fp, "fn": fn,
    }


def save_experiment_artifacts(output_dir: str, model_id: int, machine: str) -> str:
    """Move dag_final.npy / test.npy into models/<machine>/ named by model_id."""
    models_dir = _models_dir(machine)
    mapping = {
        "dag_final.npy": f"dag_{model_id:04d}.npy",
        "test.npy":      f"test_{model_id:04d}.npy",
    }
    for src_name, dst_name in mapping.items():
        src = Path(output_dir) / src_name
        if src.exists():
            shutil.move(str(src), str(models_dir / dst_name))
    return str(models_dir)


# ── timing ("F1") artifacts written by fedcsl/server_app.py ──────────────────
def _timing_dir(machine: str) -> Path:
    p = Path(PROJECT_DIR) / "results" / machine / "timing"
    p.mkdir(parents=True, exist_ok=True)
    return p


def load_timing_summary(output_dir: str) -> dict | None:
    """Read timing_summary.json written by the server (output-dir), then delete it
    so a stale file from a run that crashed before producing one can't leak into
    the next run's record."""
    p = Path(output_dir) / "timing_summary.json"
    if not p.exists():
        return None
    try:
        with open(p, "r") as f:
            data = json.load(f)
    finally:
        p.unlink(missing_ok=True)
    return data


def save_timing_artifacts(output_dir: str, model_id: int, machine: str) -> str | None:
    """Move timing_clients.csv (per-client lap times) into results/<machine>/timing/."""
    src = Path(output_dir) / "timing_clients.csv"
    if not src.exists():
        return None
    dst = _timing_dir(machine) / f"timing_{model_id:04d}.csv"
    shutil.move(str(src), str(dst))
    return str(dst)


# ── CSV manager (unit-testable) ──────────────────────────────────────────────
class CsvManager:
    def __init__(self, machine: str):
        self.machine = machine
        self.exp_csv = _results_dir(machine) / "experiments.csv"
        self.res_csv = _results_dir(machine) / "results.csv"
        self.timing_csv = _results_dir(machine) / "timing_summary.csv"
        self._ensure(self.exp_csv, EXPERIMENTS_COLUMNS)
        self._ensure(self.res_csv, RESULTS_COLUMNS)
        self._ensure(self.timing_csv, TIMING_SUMMARY_COLUMNS)

    @staticmethod
    def _ensure(path: Path, cols: list):
        if not path.exists():
            with open(path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(cols)
            return
        with open(path, "r", newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        header = rows[0] if rows else []
        if header == cols:
            return
        # Older file (from before the algorithm / FedCSL-HD columns were added):
        # the new columns were only appended at the end, so upgrade it in place:
        # new header, and old rows get empty values in the new columns.
        if header == cols[:len(header)]:
            n_new = len(cols) - len(header)
            with open(path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(cols)
                for row in rows[1:]:
                    writer.writerow(row + [""] * n_new)
            print(f"  [INFO] {path.name}: added the new columns {cols[len(header):]}")
            return
        # Anything else: stop, so that rows never end up under the wrong headers.
        raise SystemExit(
            f"{path} has an unexpected column layout. Rename or move it "
            f"(a new one will be created on the next run).")

    @staticmethod
    def _max_first_col(path: Path) -> int:
        if not path.exists():
            return 0
        mx = 0
        with open(path, "r", newline="", encoding="utf-8") as f:
            for row in csv.reader(f):
                if row and row[0].isdigit():
                    mx = max(mx, int(row[0]))
        return mx

    def next_exp_id(self) -> int:
        return self._max_first_col(self.exp_csv) + 1

    def next_model_id(self) -> int:
        return self._max_first_col(self.res_csv) + 1

    def append_experiment(self, exp_id: int, cfg: dict) -> None:
        row = {"exp_id": exp_id}
        for ck, col in _KEYMAP.items():
            if col != "exp_id":
                row[col] = cfg.get(ck, GLOBAL_DEFAULTS.get(ck, ""))
        with open(self.exp_csv, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=EXPERIMENTS_COLUMNS, extrasaction="ignore").writerow(row)

    def append_result(self, model_id: int, exp_id: int, cfg: dict, metrics: dict) -> None:
        row = {
            "model_id": model_id, "exp_id": exp_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "dataset": cfg.get("dataset"), "num_nodes": metrics.get("num_nodes", cfg.get("num-nodes")),
            "num_clients": cfg.get("num-clients"), "num_samples": cfg.get("num-samples"),
            "partition_scheme": cfg.get("partition-scheme"),
            "alpha": cfg.get("alpha"), "max_k": cfg.get("max-k"), "data_seed": cfg.get("data-seed"),
            "algorithm": cfg.get("algorithm", GLOBAL_DEFAULTS["algorithm"]),
        }
        row.update({k: metrics.get(k, "") for k in (
            "is_dag", "shd", "tpr", "fdr", "fpr", "f1", "gscore",
            "precision", "recall", "tp", "fp", "fn", "n_edges_skeleton", "elapsed_s")})
        with open(self.res_csv, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=RESULTS_COLUMNS, extrasaction="ignore").writerow(row)

    def append_timing(self, model_id: int, exp_id: int, timing: dict, outer_elapsed: float) -> None:
        """One row per run with the server-side timing breakdown ('F1' summary)."""
        row = {
            "model_id": model_id, "exp_id": exp_id,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "dataset": timing.get("dataset"), "machine": self.machine,
            "num_clients": timing.get("num_clients"),
            "round1_wall_s": timing.get("round1_wall_s"),
            "round2_wall_s": timing.get("round2_wall_s"),
            "train_elapsed_s": timing.get("train_elapsed_s"),
            "results_time_s": timing.get("results_time_s"),
            "total_server_s": timing.get("total_server_s"),
            "outer_elapsed_s": outer_elapsed,
        }
        with open(self.timing_csv, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=TIMING_SUMMARY_COLUMNS, extrasaction="ignore").writerow(row)

    def load_experiments_range(self, id_range: str) -> list:
        if not self.exp_csv.exists():
            return []
        lo, hi = (id_range.split("-") + [id_range])[:2] if "-" in id_range else (id_range, id_range)
        lo, hi = int(lo), int(hi)
        out = []
        with open(self.exp_csv, "r", newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    if lo <= int(row["exp_id"]) <= hi:
                        out.append(row)
                except (ValueError, KeyError, TypeError):
                    pass
        return out


# ── launching flwr run ───────────────────────────────────────────────────────
def _kill_stale_flower() -> None:
    """Kill leftover Flower daemons so a new run starts a FRESH local runtime.

    Crucial on shared HPC nodes: Flower's 'local-simulation' reuses an already
    running SuperLink/SuperExec, so a daemon left behind by a previous job (under
    a different conda env) gets reused and loads the ClientApp in the wrong env
    -> 'ModuleNotFoundError'. (See hpc/hydra_env.pbs, job 12653642.)
    """
    if sys.platform == "win32":
        for name in ("flower-superlink.exe", "flwr-simulation.exe", "raylet.exe"):
            subprocess.run(["taskkill", "/F", "/IM", name, "/T"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif not os.environ.get("SLURM_JOB_ID"):
        # Local dev only. Under SLURM the cleanup is done safely (squeue-aware,
        # sparing the user's OTHER active Flower jobs) by hpc/hydra_env.pbs, so
        # we must NOT run a blunt user-wide pkill here that could kill siblings.
        pattern = ("flower-superlink|flower-superexec|flower-supernode|"
                   "flower-simulation|flwr-simulation|flwr-serverapp|flwr-clientapp")
        subprocess.run(["pkill", "-9", "-u", os.environ.get("USER", ""), "-f", pattern],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def _flwr_cmd_prefix() -> list[str]:
    """Execute Flower CLI in the current interpreter to avoid launcher mismatch."""
    return [sys.executable, "-c", "from flwr.cli.app import app; app()"]


def _run_config_str(cfg: dict) -> str:
    parts = []
    for k, v in cfg.items():
        if v is None or v == "":
            continue
        if isinstance(v, str):
            # flwr parses this as TOML: backslashes and quotes must be escaped,
            # or a Windows path (C:\Users\...) breaks the parser ('\U' is an
            # invalid Unicode escape). After TOML parsing it is the native path again.
            esc = v.replace("\\", "\\\\").replace('"', '\\"')
            parts.append(f'{k}="{esc}"')
        else:
            parts.append(f"{k}={v}")
    return " ".join(parts)


def run_once(cfg: dict, verbose: bool = True, max_parallel: int | None = None) -> tuple[int, str, float]:
    """Run one `flwr run` with the given (hyphen-keyed) config. Returns (exit, output, elapsed)."""
    _kill_stale_flower()
    num_clients = int(cfg.get("num-clients", 5))
    run_cfg = dict(cfg)
    run_cfg["output-dir"] = PROJECT_DIR.replace("\\", "/")

    # ── Ray / Flower simulation resource sizing ──────────────────────────────
    # Parallelism model (verified against Flower's RayBackend):
    #   * Each ClientApp runs in its OWN Ray actor = its OWN OS process.
    #   * The actor pool size (how many clients run AT THE SAME TIME) is, per
    #     flwr/simulation/ray_transport/ray_actor.py::pool_size_from_resources,
    #         floor(init_args_num_cpus / client_resources_num_cpus)
    #     i.e. parallelism comes from the number of concurrent actors: to run N
    #     clients in parallel we must let N actors run at once.
    #
    # IMPORTANT (Hydra/SLURM): os.cpu_count() reports the PHYSICAL cpu count of
    # the whole node, not the cgroup-restricted slice SLURM gave this job
    # (--cpus-per-task=8 on a 64-core shared node). Ray autodetects "all system
    # resources" by default, so letting it see/request more CPUs than the cgroup
    # allows makes the raylet fail to start ("node timed out ... GCS overloaded").
    # os.sched_getaffinity(0) respects the cgroup CPU mask (Linux; falls back to
    # cpu_count on Windows), so pin ray.init(num_cpus=...) to exactly that.
    try:
        host_cpus = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        host_cpus = os.cpu_count() or 1
    host_cpus = max(1, host_cpus)

    # How many clients to run concurrently. Cap by the
    # requested value, the number of clients, and host_cpus (can't run more
    # actors than CPUs Ray sees). max_parallel=None -> try to run all clients
    # in parallel.
    want = int(max_parallel) if max_parallel else num_clients
    num_parallel = max(1, min(want, num_clients, host_cpus))
    # Choose CPUs-per-client so that floor(host_cpus / client_cpus) >= num_parallel.
    client_cpus = max(1, host_cpus // num_parallel)
    pool_actors = host_cpus // client_cpus
    print(f">>> Ray sizing: host_cpus={host_cpus} num_clients={num_clients} "
          f"num_parallel={num_parallel} client_cpus={client_cpus} "
          f"actor_pool≈{pool_actors} (=> up to {min(pool_actors, num_clients)} "
          f"clients in parallel)")

    fed_cfg = [
        f"num-supernodes={num_clients}",
        # Small per-client CPU budget => many actors fit => clients run in parallel.
        f"client-resources-num-cpus={client_cpus}",
        # Pin Ray's ray.init() resource view to the cgroup-restricted count.
        f"init-args-num-cpus={host_cpus}",
        "init-args-num-gpus=0",
        # (Ray's dashboard is already off by default via Flower: RayBackend does
        #  ray_init_args.setdefault("include_dashboard", False). include-dashboard
        #  cannot be passed through --federation-config: Flower rejects
        #  unrecognised fields -> "Unknown simulation config field".)
    ]

    cmd = _flwr_cmd_prefix() + ["run", ".", "--stream"]
    for item in fed_cfg:
        cmd += ["--federation-config", item]
    cmd += ["--run-config", _run_config_str(run_cfg)]
    print(">>> CMD:", " ".join(cmd))

    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUNBUFFERED"] = "1"
    env["FEDCSL_OUTPUT_DIR"] = PROJECT_DIR
    py_dir = str(Path(sys.executable).parent)
    scripts_dir = str(Path(py_dir) / "Scripts")
    env_path = env.get("PATH", "")
    env["PATH"] = os.pathsep.join([scripts_dir, py_dir, env_path])

    t0, lines, exit_code, proc = time.time(), [], -1, None
    try:
        proc = subprocess.Popen(cmd, cwd=PROJECT_DIR, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                                errors="replace", env=env, bufsize=1)
        for line in iter(proc.stdout.readline, ''):
            line = line.rstrip("\n")
            lines.append(line)
            if verbose:
                print(line, flush=True)
        proc.wait(timeout=7200)
        exit_code = proc.returncode
    except subprocess.TimeoutExpired:
        if proc:
            proc.kill()
            proc.wait()
        print("  [TIMEOUT] experiment cancelled")
    except Exception as exc:
        print(f"  [ERROR] {exc}")
        if proc and proc.poll() is None:
            proc.kill()
    return exit_code, "\n".join(lines), round(time.time() - t0, 2)


def _parse_skeleton_edges(output: str):
    for line in output.splitlines():
        if "Skeleton:" in line and "edges" in line:
            for tok in line.replace(":", " ").split():
                if tok.isdigit():
                    return int(tok)
    return ""


def run_and_record(cfg: dict, exp_id: int, mgr: CsvManager, visualize: bool = False,
                   max_parallel: int | None = None) -> dict:
    exit_code, output, elapsed = run_once(cfg, max_parallel=max_parallel)
    metrics = compute_metrics_from_npy(PROJECT_DIR)
    if not metrics:
        print(f"  [SKIP] No artifacts produced (exit={exit_code}). Not recorded.")
        return {"exit_code": exit_code}
    metrics["elapsed_s"] = elapsed
    metrics["n_edges_skeleton"] = _parse_skeleton_edges(output)

    model_id = mgr.next_model_id()
    save_experiment_artifacts(PROJECT_DIR, model_id, mgr.machine)
    mgr.append_result(model_id, exp_id, cfg, metrics)

    timing_summary = load_timing_summary(PROJECT_DIR)
    save_timing_artifacts(PROJECT_DIR, model_id, mgr.machine)
    if timing_summary:
        mgr.append_timing(model_id, exp_id, timing_summary, elapsed)

    print(f"\n  [OK] model_id={model_id} exp_id={exp_id} | "
          f"algorithm={cfg.get('algorithm', GLOBAL_DEFAULTS['algorithm'])} "
          f"dataset={cfg.get('dataset')} SHD={metrics['shd']} F1={metrics['f1']:.4f} "
          f"is_dag={metrics['is_dag']} ({elapsed:.1f}s)")

    if visualize:
        viz = os.path.join(PROJECT_DIR, "scripts", "visualize_dag.py")
        subprocess.run([sys.executable, viz, "--id", str(model_id),
                        "--machine", mgr.machine, "--dataset", str(cfg.get("dataset"))],
                       env={**os.environ, "PYTHONUTF8": "1", "MPLBACKEND": "Agg"})
    metrics["model_id"] = model_id
    return metrics


# ── config building ──────────────────────────────────────────────────────────
def _cfg_from_args(args) -> dict:
    cfg = {}
    for ck in ("dataset", "num-nodes", "num-clients", "num-samples", "partition-scheme",
               "sem-type", "n-bins", "data-seed", "graph-seed", "alpha", "max-k",
               "num-server-rounds", "data-dir",
               "algorithm", "clustering", "min-vars", "k-max", "max-sx"):
        v = getattr(args, ck.replace("-", "_"), None)
        if v is not None:
            cfg[ck] = v
    return cfg


def _csv_value(val: str):
    """CSV cells are text; give numbers back their type ("25" -> 25, "0.01" -> 0.01)
    so they reach Flower with the same type as in pyproject.toml."""
    try:
        return int(val)
    except ValueError:
        pass
    try:
        return float(val)
    except ValueError:
        return val


def _cfg_from_csv_row(row: dict) -> dict:
    inv = {v: k for k, v in _KEYMAP.items()}
    cfg = {}
    for col, val in row.items():
        if col in inv and val not in (None, "", "None"):
            cfg[inv[col]] = _csv_value(val)
    return cfg


# ── interactive menu ─────────────────────────────────────────────────────────
def _prompt(msg, default=""):
    r = input(f"{msg} [{default}]: ").strip()
    return r or default


def interactive(machine: str):
    mgr = CsvManager(machine)
    print("\n  FedCSL Experiment Runner")
    print("  " + "-" * 44)
    print("  1. Run experiments from experiments.csv")
    print("  2. Run a single experiment")
    print("  3. Exit")
    choice = _prompt("  Option", "2")

    if choice == "1":
        rng = _prompt("  Range of exp_ids (e.g. 1-5 or 3)", "1")
        rows = mgr.load_experiments_range(rng)
        if not rows:
            print("  No experiments found in that range.")
            return
        for row in rows:
            cfg = _cfg_from_csv_row(row)
            run_and_record(cfg, int(row["exp_id"]), mgr, visualize=False)
    elif choice == "2":
        cfg = {
            "algorithm": _prompt("  algorithm (fedcsl|fedcsl-hd)", "fedcsl"),
            "dataset": _prompt("  dataset (child|sachs|alarm|simulation)", "child"),
            "num-clients": int(_prompt("  num-clients", "5")),
            "num-samples": int(_prompt("  num-samples (per-client avg)", "6000")),
            "partition-scheme": _prompt("  partition-scheme (unequal|equal)", "unequal"),
            "alpha": float(_prompt("  alpha", "0.01")),
            "max-k": int(_prompt("  max-k", "3")),
            "data-seed": int(_prompt("  data-seed", "2022")),
        }
        if cfg["dataset"] == "simulation":
            cfg["num-nodes"] = int(_prompt("  num-nodes", "10"))
            cfg["sem-type"]  = _prompt("  sem-type", "linear")
            cfg["n-bins"]    = int(_prompt("  n-bins", "2"))
        viz = _prompt("  visualize after run? (y/n)", "y").lower().startswith("y")
        exp_id = mgr.next_exp_id()
        mgr.append_experiment(exp_id, cfg)
        run_and_record(cfg, exp_id, mgr, visualize=viz)


def main():
    p = argparse.ArgumentParser(description="FedCSL experiment runner")
    p.add_argument("--machine", default=GLOBAL_DEFAULTS["machine"])
    p.add_argument("--batch", default=None, help="run exp_id range from experiments.csv, e.g. 1-5")
    p.add_argument("--algorithm", choices=["fedcsl", "fedcsl-hd"])
    p.add_argument("--dataset")
    p.add_argument("--num-nodes", type=int)
    p.add_argument("--num-clients", type=int)
    p.add_argument("--num-samples", type=int)
    p.add_argument("--partition-scheme", choices=["unequal", "equal"])
    p.add_argument("--sem-type")
    p.add_argument("--n-bins", type=int)
    p.add_argument("--data-seed", type=int)
    p.add_argument("--graph-seed", type=int)
    p.add_argument("--alpha", type=float)
    p.add_argument("--max-k", type=int)
    p.add_argument("--num-server-rounds", type=int)
    p.add_argument("--data-dir", help="folder with pre-generated client_<id>.npy "
                                      "(Bechmarking-Suite). partition.py loads and "
                                      "discretises them instead of regenerating the data.")
    # FedCSL-HD settings (ignored by FedCSL)
    p.add_argument("--clustering", choices=["auto", "pef", "none"])
    p.add_argument("--min-vars", type=int)
    p.add_argument("--k-max", type=int)
    p.add_argument("--max-sx", type=int)
    p.add_argument("--max-parallel-clients", type=int,
                   help="how many clients to run CONCURRENTLY. Each concurrent client is "
                        "one Ray actor/process. Default: run all clients in parallel "
                        "(capped by CPUs).")
    p.add_argument("--visualize", action="store_true")
    args = p.parse_args()

    mgr = CsvManager(args.machine)

    if args.batch:
        for row in mgr.load_experiments_range(args.batch):
            run_and_record(_cfg_from_csv_row(row), int(row["exp_id"]), mgr,
                           visualize=args.visualize, max_parallel=args.max_parallel_clients)
        return

    cfg = _cfg_from_args(args)
    if cfg:  # at least one override → non-interactive single run
        exp_id = mgr.next_exp_id()
        mgr.append_experiment(exp_id, cfg)
        run_and_record(cfg, exp_id, mgr, visualize=args.visualize,
                       max_parallel=args.max_parallel_clients)
    else:
        interactive(args.machine)


if __name__ == "__main__":
    main()
