# FedCSL-Flower — Federated Causal Structure Learning with Flower (+ MATLAB)

FedCSL learns the structure of a causal DAG from **discrete/categorical** data
distributed across clients, without sharing raw data. It is a **2-round**
federated algorithm:

1. **Round 1 — Neighbour learning.** Each client runs HITON-PC (G² CI test) for
   every variable and reports its candidate-neighbour mask + a client weight
   `w_k`. The server aggregates them into a global skeleton `S*`.
2. **Round 2 — Orientation.** Each client orients `S*` locally with
   hill-climbing (BDeu score). The server aggregates the oriented DAGs into the
   final DAG.

The HITON-PC / BDeu / hill-climbing kernels run in **MATLAB** via the MATLAB
Engine API for Python (`fedcsl/matlab_bridge.py`); the federation and all
aggregation run in **Python/Flower**.

> **Which paper?** This port implements the original **FedCSL** (Guo, Yu, Liu,
> Li. *FedCSL: A Scalable and Accurate Approach to Federated Causal Structure
> Learning.* AAAI-24, pp. 12235–12243 —
> [reference code](https://github.com/Xianjie-Guo/FedCSL)). It is **not**
> FedCSL-HD (NNICE-2025), the later divide-and-conquer/clustering method for
> high-dimensional data that merely uses FedCSL as a baseline. For exactly where
> this implementation follows or departs from the AAAI-24 algorithm, see
> [Paper vs Flower port](#paper-aaai-24-vs-this-flower-port).

> **v2.0** integrates the **same benchmark/simulation data pipeline, partition
> and metrics as [FedDAG-Flower](../FedDAG-Flower)** so the two methods can be
> compared on the same footing (see [Honest comparison](#honest-comparison-with-feddag)).

> ⚠️ **Warning:** This project must run on Flower 1.29.0. Due to the Flower App Bundle being overhauled to only include certain file extensions, .m files from MATLAB would not get bundled, breaking the algorithm for Flower 1.30 and beyond.

---

## What's shared with FedDAG (the "same playing field")

| Aspect | How it's shared |
|---|---|
| **Data source** | `fedcsl/datasets/benchmarks.py` is vendored from FedDAG — `sachs` (11), `child` (20), `alarm` (37) load from the same cached `data/benchmarks/*.npy`. |
| **Simulation** | `fedcsl/datasets/simulation.py` is the same Erdős–Rényi + SEM generator. Since FedCSL is discrete, the continuous SEM output is **discretised** per variable (`n-bins`) before use. |
| **Partition** | Unequal arithmetic split (FedCSL paper Eq. 11 / `com_func/split_dataset.m`), now also available in FedDAG via `partition-scheme=unequal`. Both frameworks see **byte-identical** per-client data. |
| **Ground truth** | `get_true_dag()` — same `B_true` (convention `B[i,j]=1 ⇒ i→j`). |
| **Metrics** | `fedcsl/evaluation.py` `MetricsDAG` — same SHD / TPR / FDR / FPR / F1 / G-score code as FedDAG. |

FedCSL is simpler than FedDAG (no Augmented-Lagrangian, learning rate, or
thresholds), so its config and `results.csv` are a direct subset.

---

## Install

```bash
# 1. Environment (conda recommended; the MATLAB engine pins the Python version)
conda create -n fedcsl python=3.10 -y
conda activate fedcsl

# 2. Project + Python deps
cd FedCSL-Flower
pip install -e .

# 3. MATLAB Engine API for Python
#    Since R2022b, MathWorks publishes this on PyPI. You can install it directly:
#    pip install matlabengine
#    (verify:  python -c "import matlab.engine")
```

Benchmark data (`data/benchmarks/`) ships with the repo, so no downloads are
needed for `sachs` / `child` / `alarm`.

> **`import matlab.engine` fails?** A stray pip package named `matlab`
> (`…/site-packages/matlab.py`) shadows the real engine. Remove it
> (`python -m pip uninstall -y matlab`) and reinstall the MATLAB Engine API from
> `<matlabroot>/extern/engines/python`. The runner prints this exact hint when
> the engine isn't importable.

---

## Run

> **The experiment runner is the recommended way to run.** It boots Flower's
> built-in `local-simulation` federation, sets `num-supernodes`, fixes UTF-8
> output on Windows, checks the MATLAB engine, then writes the results CSV, saves
> the model, and (optionally) renders the visualisation. Running the raw Flower
> CLI (Option B) does the same training but without the CSV/model bookkeeping.

### Option A — Experiment runner (recommended)

```bash
python scripts/run_experiments.py                 # interactive menu
python scripts/run_experiments.py --dataset child --num-clients 5 --visualize
python scripts/run_experiments.py --dataset simulation --num-nodes 10 --sem-type linear --n-bins 2
python scripts/run_experiments.py --batch 1-5     # re-run exp ids from experiments.csv
```

The runner assigns `exp_id`/`model_id`, writes `results/<machine>/results.csv`
+ `experiments.csv`, moves the model into `models/<machine>/dag_<id>.npy` /
`test_<id>.npy`, and (with `--visualize`) renders `visualization_<id>.png`.

### Option B — Flower CLI directly

The app runs on Flower's built-in **`local-simulation`** federation, so no
`[tool.flwr.federations]` block is needed in `pyproject.toml`. Pass the
federation name positionally and set `num-supernodes` (which **must equal**
`num-clients`) via `--federation-config`:

```bash
# uses the pyproject.toml config as-is
flwr run . local-simulation --stream --federation-config "num-supernodes=5"

# override config on the command line
flwr run . local-simulation --stream \
  --federation-config "num-supernodes=5" \
  --run-config 'dataset="child" num-clients=5 num-samples=6000 partition-scheme="unequal"'
```

This saves `dag_final.npy` + `test.npy` to the project root and prints the final
metric block (MetricsDAG).

> **Windows PowerShell:** set `$env:PYTHONUTF8 = "1"` before `flwr run` to avoid
> `UnicodeEncodeError` on Flower's rich output. The runner does this for you.

### Visualise a saved model

```bash
python scripts/visualize_dag.py --id 1                 # by model_id
python scripts/visualize_dag.py --dag dag_final.npy --test test.npy --dataset child
```

Panels: estimated-DAG heatmap, estimated graph, estimated-vs-truth comparison
(TP/FP/FN), true-DAG heatmap, true graph, and a metrics table.

---

## Configuration (`pyproject.toml` → `[tool.flwr.app.config]`)

| Key | Default | Meaning |
|---|---|---|
| `dataset` | `child` | `child` \| `sachs` \| `alarm` \| `simulation` |
| `num-clients` | 5 | federated clients (= `num-supernodes`) |
| `num-samples` | 6000 | **per-client average**; total = `num-samples × num-clients` |
| `partition-scheme` | `unequal` | `unequal` (Eq. 11) \| `equal` |
| `n-bins` | 2 | categories per variable when discretising `simulation` |
| `alpha` | 0.01 | G² CI-test significance |
| `max-k` | 3 | max conditioning-set size in HITON-PC |
| `num-nodes` | 10 | nodes (only for `simulation`) |
| `graph-degree` | 1.0 | average edges per node (only for `simulation`) |
| `sem-type` | `linear` | SEM for `simulation` (`linear`/`mlp`/`mim`/`gp`/`gp-add`) |
| `data-seed` / `graph-seed` | 2022 / 42 | reproducibility |
| `machine` | `PC` | sub-folder under `results/` and `models/` |

`fedcsl/config.py` is the single source of defaults; `pyproject.toml` and
`--run-config` override it.

---

## Metrics

After training, the final binary DAG `B_est` is compared to `B_true` with
`MetricsDAG` (identical to FedDAG):

| Metric | Direction | Meaning |
|---|---|---|
| SHD | lower | edge insertions + deletions + reversals to match the truth |
| TPR | higher | recall of true edges |
| FDR / FPR | lower | wrong predictions |
| Precision / Recall / F1 | higher | standard edge-classification |
| G-score | higher | `max(0, TP − FP) / (TP + FN)` |
| is_dag | true | acyclicity of the result |

> The original FedCSL skeleton-based metric (MATLAB baseline `SHD=3, F1=0.9167`
> on Child) is still printed as a *legacy* line, but the comparison metric is
> `MetricsDAG`.

---

## Honest comparison with FedDAG

Both projects consume **identical per-client data** when given the same
`dataset` / `num-clients` / `num-samples` / `data-seed` / `partition-scheme`.
FedDAG defaults to `partition-scheme=equal`; to match FedCSL's realistic
unequal split, run FedDAG with:

```bash
# in FedDAG-Flower
flwr run . --stream --run-config 'dataset="child" partition-scheme="unequal" ...'
```

Reproduce the parity check (benchmarks are byte-identical; simulation is
identical *before* FedCSL discretises it):

```python
import sys; sys.path += ["../FedCSL-Flower", "../FedDAG-Flower"]
import numpy as np, fedcsl.datasets as csl
from fedag.datasets.partition import load_partition as dag
cfg = {"dataset":"child","num-clients":5,"num-samples":2400,"data-seed":2022,"partition-scheme":"unequal"}
for k in range(5):
    assert np.array_equal(csl.load_partition(k,5,cfg), np.rint(dag(k,5,cfg)[0]).astype(int))
```

> **Caveat (simulation only):** FedDAG trains on the continuous SEM data; FedCSL
> trains on the *discretised* version of the same samples (it cannot consume
> continuous data). On the discrete benchmarks (`sachs`/`child`/`alarm`) both
> see exactly the same data.

---

## Benchmarking-Suite integration (`bench_entrypoint.py`)

The sibling **Bechmarking-Suite** orchestrator can run FedCSL against other
federated causal-discovery algorithms on identical data. It never touches
FedCSL's internals — it talks to **one contract** exposed by
[`bench_entrypoint.py`](bench_entrypoint.py) at the repo root:

```bash
# Bechmarking-Suite invokes exactly this (you normally don't run it by hand):
python bench_entrypoint.py run \
    --exp-json <spec.json> --data-dir <pre-generated scenario> --output-dir <per-run dir>
# → writes <output-dir>/bench_result.json  {status, shd, tpr, fdr, fpr, f1, is_dag, runtime_s, extra:{...}}

python bench_entrypoint.py resources --exp-json <spec.json> [--data-dir <dir>]
# → prints {"cpus_per_task", "mem_per_cpu", "time_limit"} — FedCSL's own SLURM estimate
```

What this wrapper does (all FedCSL-specific logic lives here, not in the
orchestrator):

- Translates the generic `spec.json` into FedCSL's run-config and reuses the
  **real** `scripts/run_experiments.py` internals (the Ray/MATLAB engine-pool
  sizing, `_run_config_str`, `compute_metrics_from_npy`, `MetricsDAG`) — so the
  numbers are identical to a manual FedCSL run.
- Writes the metrics into a **per-run `output-dir`** (not the shared repo root),
  so several concurrent runs on the same repo copy don't clobber each other's
  `dag_final.npy` — this is what makes the Hydra job pool safe.
- Declares FedCSL's own SLURM resources from the number of concurrent MATLAB
  seats (`max-parallel-clients`), so each algorithm asks for what it actually
  needs instead of a one-size-fits-all guess.

There's also [`hpc/env_setup.sh`](hpc/env_setup.sh) — sourced by the
orchestrator's single `generic_job.pbs` on Hydra to load the FedCSL env + MATLAB
module and isolate each job's Flower SuperLink port (the fix for the
cross-job `No module named 'matlab'` collision). Adding FedCSL to the benchmark
is a **single entry** in the orchestrator's `configs/algorithms.yaml`; see
Bechmarking-Suite's `docs/adding_a_new_algorithm.md`.

---

## Paper (AAAI-24) vs this Flower port

This repo is a faithful **re-implementation** of FedCSL (AAAI-24), not a literal
copy: the CSL math (HITON-PC + G² CI test, BDeu, hill-climbing) lives in the
original MATLAB kernels under `com_func/`, while the federation, the weighted
aggregation (Steps 1-3/1-4, Eq. 7–10), and all bookkeeping are rewritten in
Python on top of Flower 1.29. A few choices below deliberately deviate from the
paper for engineering or comparison reasons — they are listed so results can be
read without surprises.

### What is faithful to the paper

| Paper element | Where in this port |
|---|---|
| 2-round structure: neighbour learning → orientation | `server_app.py` `FedCSLStrategy` (exactly `num-server-rounds = 2`) |
| HITON-PC neighbours via G² CI test | `com_func/HITONPC_G2_plus.m` ← `matlab_bridge.hiton_pc` |
| Client weight from CI-test p-values (Eq. 1–2) | `com_func/calculate_weight.m` (p-values linearly mapped to `[0,1]`, mean) |
| Weighted neighbour vote (Steps 1-3 / 1-4) + TGS | `task.aggregate_neighbors` / `task.build_tgs` |
| Asymmetric-edge correction (Eq. 7–8) | `task.correct_asymmetric_edges` |
| Weighted orientation aggregation (Eq. 9–10) | `task.aggregate_orientations` |
| Local hill-climbing with BDeu over `tril(S*)` | `com_func/fedcsl_orient_local.m` ← `matlab_bridge.hill_climb` |
| **Uneven sample split (Eq. 11)** — the paper's core scenario | `partition_sizes(..., "unequal")` (= `com_func/split_dataset.m`) |

### Where the port deviates

| # | Paper | This Flower port | Why |
|---|---|---|---|
| 1 | Boundary tie-breaks defined on `>` | `correct_asymmetric_edges` keeps an edge when `score >= 0`; `aggregate_orientations` resolves a tie `A*(i,j) == A*(j,i) ≠ 0` as `Xi → Xj` (paper Eq. 10 keeps `Xi ← Xj` and Eq. 8 keeps only when `score > 0`). | Pre-existing `>=` vs `>` discrepancy; rarely triggered, but it can flip a single edge on exact ties. |
| 2 | Aggregation does not add an explicit global-acyclicity repair step. | A post-aggregation **cycle-breaking** pass (`_force_dag_by_cycle_breaking`) removes the weakest (lowest weighted-support) directed edge in each remaining cycle so the output is guaranteed acyclic (`is_dag = True`). | The honest comparison reports `MetricsDAG` over a strict DAG; without this a residual cycle could leak through. |
| 3 | Discrete benchmark datasets only. | Same discrete benchmarks **plus** an optional `simulation` path that **discretises** the continuous SEM output per-variable (`n-bins`, quantile) before HITON-PC. | Lets FedCSL run on the *same* generator FedDAG uses; FedCSL cannot consume continuous data (documented caveat above). |
| 4 | Evaluation: skeleton-based SHD + F1 (Guo et al. convention). | Reports **`MetricsDAG`** (SHD/TPR/FDR/FPR/F1/G-score, identical code to FedDAG); the original skeleton SHD/F1 is kept only as a *legacy* printout. | Single, shared metric so FedCSL and FedDAG numbers are directly comparable. |
| 5 | Benchmarks Child(20), Insurance(27), Alarm(37), Pigs(441), Gene(801). | Only `sachs`(11) / `child`(20) / `alarm`(37) ship here. | Limited to the datasets shared with the FedDAG harness; high-dimensional ones are out of scope for this port. |
| 6 | `n` is the fixed **total** sample size (paper uses `n = 5000`). | `num-samples` is the **per-client average**; total = `num-samples × num-clients`. | Config framing that keeps equal-vs-unequal runs at the same overall data budget. |
| 7 | Algorithm described framework-agnostically; one CSL engine. | Realised as a Flower `ServerApp`/`ClientApp`, with a **MATLAB engine pool** (`MatlabEnginePool`, round-robin per client) so multiple licences/installs run clients in parallel. | Pure infrastructure; does not change the math, only wall-clock time. |

> The deviations are intentionally small and local. Items **1–2** are the only
> ones that can change the *output graph* (and only on edge ties / residual
> cycles); **3–7** are about scope, evaluation, and plumbing.

---

## Tests

```bash
python -m pytest tests/ -q     # partition sizes, discretisation, MetricsDAG wiring
```

---

## Project structure

```
FedCSL-Flower/
├── data/benchmarks/          # cached sachs/child/alarm DAGs + data (shared with FedDAG)
├── fedcsl/                   # the Flower app + shared harness
│   ├── client_app.py         # HITON-PC (R1) + hill-climbing (R2) via MATLAB
│   ├── server_app.py         # 2-round strategy + get_true_dag + MetricsDAG + save
│   ├── task.py               # server-side aggregation (skeleton + orientation)
│   ├── config.py             # single source of defaults
│   ├── matlab_bridge.py      # MATLAB Engine wrapper (HITON-PC / weight / hill-climb)
│   ├── datasets/             # benchmarks.py, simulation.py, partition.py (+ discretise)
│   ├── evaluation.py         # MetricsDAG  (vendored from FedDAG)
│   └── metrics.py            # compute_h / is_dag  (vendored from FedDAG)
├── scripts/
│   ├── run_experiments.py    # runner: CSV + ids + flwr run + metrics-from-npy + viz
│   └── visualize_dag.py      # binary-DAG dashboard
├── com_func/                 # MATLAB kernels (HITON-PC, BDeu, hill-climbing, …)
├── results/<machine>/        # generated: results.csv + experiments.csv
├── models/<machine>/         # generated: dag_<id>.npy, test_<id>.npy, visualization_<id>.png
├── fedcsl_centralized.py     # single-process reference (legacy, Child txt)
└── pyproject.toml
```
