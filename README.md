# FedCSL-Flower — Federated Causal Structure Learning with Flower

FedCSL learns the structure of a causal DAG from **discrete/categorical** data
distributed across clients, without sharing raw data. It is a **2-round**
federated algorithm:

1. **Round 1 — Neighbour learning.** Each client runs HITON-PC (G² CI test) for
   every variable and reports its candidate-neighbour mask + a client weight
   `w_k`. The server aggregates them into a global skeleton `S*`.
2. **Round 2 — Orientation.** Each client orients `S*` locally with
   hill-climbing (BDeu score). The server aggregates the oriented DAGs into the
   final DAG.

Everything runs in **Python/Flower**: the HITON-PC / BDeu / hill-climbing
client steps are Python ports of the original MATLAB code, in `fedcsl/csl/`
(see [Python port](#python-port-no-matlab)). MATLAB is not needed.

> **Which paper?** This port implements the original **FedCSL** (Guo, Yu, Liu,
> Li. *FedCSL: A Scalable and Accurate Approach to Federated Causal Structure
> Learning.* AAAI-24, pp. 12235–12243 —
> [reference code](https://github.com/Xianjie-Guo/FedCSL)). For exactly where
> this implementation follows or departs from the AAAI-24 algorithm, see
> [Paper vs Flower port](#paper-aaai-24-vs-this-flower-port).
>
> **FedCSL-HD** (Ding et al., NNICE-2025), the later divide-and-conquer/clustering
> method for high-dimensional data, is implemented in the same project
> (`fedcsl_hd/`). Select it with the config key `algorithm="fedcsl-hd"`; details
> in [`fedcsl_hd/README.md`](fedcsl_hd/README.md).
>
> **DC-FNCD** (Guo et al., KDD '26), federated causal discovery for continuous
> nonlinear data, is also implemented (`dc_fncd/`). Select it with
> `algorithm="dc-fncd"`; details in [DC-FNCD](#dc-fncd).

> **v2.0** integrates the **same benchmark/simulation data pipeline, partition
> and metrics as FedDAG-Flower** so the two methods can be
> compared on the same footing (see [Honest comparison](#honest-comparison-with-feddag)).

> ⚠️ **Flower version:** pinned to `flwr==1.29.0`; all results and tests were
> produced with it.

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
# 1. Environment (conda recommended)
conda create -n fedcsl python=3.10 -y
conda activate fedcsl

# 2. Project + Python deps
cd FedCSL-Flower
pip install -e .

# 3. Only needed to run the tests
pip install pytest
```

Benchmark data (`data/benchmarks/`) ships with the repo, so no downloads are
needed for `sachs` / `child` / `alarm` (nor for the pre-generated `pigs` /
`link` caches — see [Datasets](#datasets)).

---

## Run

> **The experiment runner is the recommended way to run.** It sizes Ray so that
> N clients run concurrently, sets `num-supernodes`,
> fixes UTF-8 output on Windows, then writes the
> results CSV, saves the model + timing report, and (optionally) renders the
> visualisation. Running the raw Flower CLI (Option B) does the same training
> but without the CSV/model bookkeeping.

### Option A — Experiment runner (recommended)

```bash
python scripts/run_experiments.py                 # interactive menu
python scripts/run_experiments.py --dataset child --num-clients 5 --visualize
python scripts/run_experiments.py --algorithm fedcsl-hd --dataset alarm --num-clients 8
python scripts/run_experiments.py --dataset simulation --num-nodes 10 --sem-type linear --n-bins 2
python scripts/run_experiments.py --batch 1-5     # re-run exp ids from experiments.csv
```

The runner assigns `exp_id`/`model_id`, writes `results/<machine>/results.csv`
+ `experiments.csv` + `timing_summary.csv`, moves the model into
`models/<machine>/dag_<id>.npy` / `test_<id>.npy` and the per-client lap times
into `results/<machine>/timing/timing_<id>.csv`, and (with `--visualize`)
renders `models/<machine>/visualization_<id>.png`. Ids are zero-padded to 4
digits (`dag_0001.npy`). An existing `experiments.csv` / `results.csv` from
before the `algorithm` columns is upgraded automatically (new columns added at
the end, old rows keep their values).

Runner flags (all optional; anything not passed falls back to the
`pyproject.toml` value):

| Flag | Meaning |
|---|---|
| `--algorithm {fedcsl,fedcsl-hd}` | which algorithm to run (default `fedcsl`) |
| `--machine NAME` | sub-folder under `results/` and `models/` (default `PC`) |
| `--batch 1-5` | re-run the `exp_id` range stored in `experiments.csv` |
| `--dataset`, `--num-nodes`, `--num-clients`, `--num-samples` | data knobs |
| `--partition-scheme {unequal,equal}`, `--sem-type`, `--n-bins` | split / simulation knobs |
| `--data-seed`, `--graph-seed`, `--alpha`, `--max-k`, `--num-server-rounds` | algorithm / reproducibility knobs |
| `--clustering {auto,pef,none}`, `--min-vars`, `--k-max`, `--max-sx` | FedCSL-HD settings (see [`fedcsl_hd/README.md`](fedcsl_hd/README.md)) |
| `--data-dir DIR` | use pre-generated `client_<id>.npy` (Bechmarking-Suite) instead of regenerating data |
| `--max-parallel-clients N` | how many clients run **concurrently**. Default: all clients, capped by visible CPUs |
| `--visualize` | render the dashboard after the run |

### Option B — Flower CLI directly

Flower 1.29 moved what used to be the `[tool.flwr.federations]` block **out of
`pyproject.toml`** and into the Flower configuration file
(`~/.flwr/config.toml`), where it is now a **SuperLink connection**. The
positional argument of `flwr run` is the *name of a connection defined there*
(not a federation name from `pyproject.toml`), and `--federation-config`
overrides that connection's `options`:

```toml
# ~/.flwr/config.toml — created once per machine
[superlink]
default = "local-sim"

[superlink.local-sim]
address = ":local:"          # ":local:" = Flower's built-in local simulation
options.num-supernodes = 5
```

```bash
# uses the DEFAULT connection + the pyproject.toml run-config as-is
# (this is what scripts/run_experiments.py invokes, plus its Ray-sizing flags)
flwr run . --stream --federation-config "num-supernodes=5"

# name the connection explicitly and override the run-config
flwr run . local-sim --stream \
  --federation-config "num-supernodes=5" \
  --run-config 'dataset="child" num-clients=5 num-samples=6000 partition-scheme="unequal"'

# FedCSL-HD
flwr run . local-sim --stream \
  --federation-config "num-supernodes=8" \
  --run-config 'algorithm="fedcsl-hd" dataset="alarm" num-clients=8'
```

`num-supernodes` **must equal** `num-clients`. If the named connection does not
exist in `~/.flwr/config.toml`, Flower aborts with
`SuperLink connection '<name>' not found`.

This saves `dag_final.npy` + `test.npy` (plus `timing_clients.csv` /
`timing_summary.json`) to `output-dir` — the project root by default — and
prints the final metric block (MetricsDAG) and the timing table.

> **Windows PowerShell:** set `$env:PYTHONUTF8 = "1"` before `flwr run` to avoid
> `UnicodeEncodeError` on Flower's rich output. The runner does this for you.

### Visualise a saved model

```bash
python scripts/visualize_dag.py --id 1                 # by model_id
python scripts/visualize_dag.py --dag dag_final.npy --test test.npy --dataset child
```

Panels: estimated-DAG heatmap, estimated graph, estimated-vs-truth comparison
(TP/FP/FN), true-DAG heatmap, true graph, and a metrics table. With `--id` the
figure lands in `models/<machine>/visualization_<id>.png`; with explicit paths
it is written to `dag_visualization.png` in the current folder.

---

## Datasets

| Name | Nodes / edges | Where the data comes from |
|---|---|---|
| `sachs` | 11 / 17 | real observational data (bnlearn), cached in `data/benchmarks/` |
| `child` | 20 / 25 | local `child.bif` → CPD sampling, cached |
| `alarm` | 37 / 46 | local `alarm.bif` → CPD sampling, cached |
| `pigs` | 441 / 592 | bnlearn/bnrepository → CPD sampling (cache shipped for `n_total=30000`) |
| `link` | 724 / 1125 | bnlearn/bnrepository → CPD sampling (cache shipped for `n_total=30000`) |
| any other bnlearn network | — | `asia`, `insurance`, `hailfinder`, `win95pts`, `andes`, `munin`, … are accepted too; they are downloaded/parsed on first use |
| `simulation` | `num-nodes` | Erdős–Rényi DAG + SEM (FedDAG's generator), then **discretised** into `n-bins` categories |

Any `dataset` value other than `simulation` (and the empty string) is treated as
a benchmark name — `BENCHMARK_SPECS` only lists the ones whose node/edge counts
are validated.

The disk cache is keyed by **total** sample count: `<name>_<num-samples ×
num-clients>.npy`. Large networks are expensive to download, parse and sample,
and doing that lazily inside the Ray workers is slow and racey, so pre-build the
cache once:

```bash
python scripts/prepare_benchmark.py --dataset pigs link
python scripts/prepare_benchmark.py --dataset pigs --num-samples 6000 --num-clients 5
```

On Hydra use [`hpc/prepare_benchmark.pbs`](hpc/prepare_benchmark.pbs) (note the
internet caveat documented in its header).

### Bringing your own client data

Setting the `FEDERATED_DATA_PATH` environment variable makes every client load
that single `.npy`/`.csv` file instead of generating or slicing a partition —
benchmark names are rounded to integer codes, anything else is discretised with
`n-bins` / `discretize-strategy`. This bypasses `partition-scheme` and
`num-samples` entirely, so it is meant for true (non-simulated) deployments, not
for the FedDAG comparison.

---

## Configuration (`pyproject.toml` → `[tool.flwr.app.config]`)

| Key | Default | Meaning |
|---|---|---|
| `num-server-rounds` | 2 | FedCSL is always 2 rounds |
| `alpha` | 0.01 | G² CI-test significance |
| `max-k` | 3 | max conditioning-set size in HITON-PC |
| `algorithm` | `fedcsl` | `fedcsl` \| `fedcsl-hd` \| `dc-fncd` |
| `clustering` / `min-vars` / `k-max` / `max-sx` / `clusters` | `auto` / 25 / 20 / 3 / `""` | FedCSL-HD settings, see [`fedcsl_hd/README.md`](fedcsl_hd/README.md) |
| `dc-alpha` / `n-frequencies` / `n-neighbors` / `n-permutations` / `random-state` / `dc-batch` / `dc-anm-batch` / `dc-anm-one-round` / `dc-marginal-cap` | see [DC-FNCD](#dc-fncd) | DC-FNCD settings |
| `dataset` | `child` | `child` \| `sachs` \| `alarm` \| `pigs` \| `link` \| any bnlearn name \| `simulation` \| `custom` (`client_<id>.npy` + `true_dag.npy` in `data-dir`) |
| `num-clients` | 5 | federated clients (= `num-supernodes`) |
| `num-samples` | 6000 | **per-client average**; total = `num-samples × num-clients` |
| `partition-scheme` | `unequal` | `unequal` (Eq. 11) \| `equal` |
| `n-bins` | 2 | categories per variable when discretising `simulation` |
| `discretize-strategy` | `quantile` | `quantile` \| `uniform` \| `kmeans` (sklearn `KBinsDiscretizer`) |
| `num-nodes` | 10 | nodes (only for `simulation`) |
| `graph-degree` | 1.0 | average edges per node (only for `simulation`) |
| `sem-type` | `linear` | SEM for `simulation` (`linear`/`mlp`/`mim`/`gp`/`gp-add`/`quadratic`) |
| `nonlinear-type` | `mlp` | non-linear SEM kernel when `sem-type` is non-linear |
| `noise-scale` / `w-min` / `w-max` | 1.0 / 0.5 / 2.0 | simulation noise and edge-weight range |
| `data-seed` / `graph-seed` | 2022 / 42 | reproducibility |
| `data-dir` | `""` | folder with pre-generated `client_<id>.npy` (Bechmarking-Suite); empty = generate/slice normally; DC-FNCD: `B_true.txt` + `client_<k>.txt`, see [DC-FNCD](#dc-fncd) |
| `output-dir` | `.` | where `dag_final.npy` / `test.npy` / timing files are written (runner overrides it with an absolute path; `FEDCSL_OUTPUT_DIR` is the env fallback) |
| `machine` | `PC` | sub-folder under `results/` and `models/` |

`fedcsl/config.py` (`GLOBAL_DEFAULTS`) is the fallback layer used when a key is
absent from `context.run_config`; `pyproject.toml` and `--run-config` sit on top
of it, and in a normal `flwr run` **the `pyproject.toml` values above always
win**. Both layers hold the same default values. `scripts/run_experiments.py`
writes the `config.py` values into `experiments.csv` for keys you did not pass
(and `--batch` re-runs use them), so keep the two in sync when changing a default.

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
| G-score | higher | `max(0, TP − reversed/extra) / (TP + FN)` |
| is_dag | true | acyclicity of the result |

> The original FedCSL skeleton-based metric (MATLAB baseline `SHD=3, F1=0.9167`
> on Child) is still printed as a *legacy* line, but the comparison metric is
> `MetricsDAG`.

### Timing report

Every run also prints an "F1 grid" table (fastest client first) and writes it
next to the model:

* `timing_clients.csv` — one row per client: rank, client idx, engine
  idx (always -1, kept from the MATLAB version), round-1 / round-2 / total seconds. The runner moves it to
  `results/<machine>/timing/timing_<model_id>.csv`.
* `timing_summary.json` — per-round wall time, training time, metrics/saving
  time, total server time. The runner appends it as one row to
  `results/<machine>/timing_summary.csv`.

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
> continuous data). On the discrete benchmarks (`sachs`/`child`/`alarm`/…) both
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
  **real** `scripts/run_experiments.py` internals (the Ray
  sizing, `_run_config_str`, `compute_metrics_from_npy`, `MetricsDAG`) — so the
  numbers are identical to a manual FedCSL run. `extra` keys of the spec carry
  the FedCSL-only knobs (`alpha`, `max-k`, `n-bins`,
  `max-parallel-clients`) and the algorithm choice (`algorithm`: `fedcsl` |
  `fedcsl-hd`, plus the FedCSL-HD settings `clustering`, `min-vars`, `k-max`,
  `max-sx`); a spec with a non-null `strategy` is reported as
  `skipped`, since FedCSL has no strategy variants.
- Writes the metrics into a **per-run `output-dir`** (not the shared repo root),
  so several concurrent runs on the same repo copy don't clobber each other's
  `dag_final.npy` — this is what makes the Hydra job pool safe.
- Declares FedCSL's own SLURM resources from the number of concurrently running
  clients (`max-parallel-clients`), so each algorithm asks for what it actually
  needs instead of a one-size-fits-all guess.

There's also [`hpc/env_setup.sh`](hpc/env_setup.sh) — sourced by the
orchestrator's single `generic_job.pbs` on Hydra to load the FedCSL env + MATLAB
module and isolate each job's Flower SuperLink port (the fix for the
cross-job `No module named 'matlab'` collision). Adding FedCSL to the benchmark
is a **single entry** in the orchestrator's `configs/algorithms.yaml`; see
Bechmarking-Suite's `docs/adding_a_new_algorithm.md`.

### Standalone HPC jobs (VUB Hydra)

Independently of the orchestrator, `hpc/` also carries the repo's own SLURM
scripts (the `.pbs` extension is the group's convention):

| File | Purpose |
|---|---|
| [`hpc/setup_hydra.pbs`](hpc/setup_hydra.pbs) | one-time env creation (incl. the MATLAB Engine API from the cluster module) |
| [`hpc/hydra_env.pbs`](hpc/hydra_env.pbs) | common environment, `source`d by the other jobs — never submitted directly |
| [`hpc/hydra_job.pbs`](hpc/hydra_job.pbs) | run one config (`DATASET`/`NUM_CLIENTS`) or an `EXP_RANGE` batch from a CSV |
| [`hpc/prepare_benchmark.pbs`](hpc/prepare_benchmark.pbs) | pre-build the large-benchmark caches |

```bash
sbatch --export=ALL,DATASET="sachs",NUM_CLIENTS="5" hpc/hydra_job.pbs
sbatch --export=ALL,EXP_RANGE="1-5",INPUT_CSV="results/PC/experiments.csv" hpc/hydra_job.pbs
```

> **Note:** the `hpc/` scripts still load the MATLAB module and install the
> MATLAB Engine API (left over from the MATLAB version). This is no longer
> needed and will be removed.

---

## Paper (AAAI-24) vs this Flower port

This repo is a faithful **re-implementation** of FedCSL (AAAI-24), not a literal
copy: the CSL math (HITON-PC + G² CI test, BDeu, hill-climbing) is a Python port of
the original MATLAB kernels (`fedcsl/csl/`, checked against MATLAB outputs), while the federation, the weighted
aggregation (Steps 1-3/1-4, Eq. 7–10), and all bookkeeping are rewritten in
Python on top of Flower 1.29. A few choices below deliberately deviate from the
paper for engineering or comparison reasons — they are listed so results can be
read without surprises.

### What is faithful to the paper

| Paper element | Where in this port |
|---|---|
| 2-round structure: neighbour learning → orientation | `server_app.py` `FedCSLStrategy` (exactly `num-server-rounds = 2`) |
| HITON-PC neighbours via G² CI test | `fedcsl/csl/hiton_pc.py`, `fedcsl/csl/ci_tests.py` (ports of `HITONPC_G2_plus.m`, `my_g2test.m`) |
| Client weight from CI-test p-values (Eq. 1–2) | `fedcsl/csl/calculate_weight.py` (port of `calculate_weight.m`; p-values linearly mapped to `[0,1]`, mean) |
| Weighted neighbour vote (Steps 1-3 / 1-4) + TGS | `task.aggregate_neighbors` / `task.build_tgs` |
| Asymmetric-edge correction (Eq. 7–8) | `task.correct_asymmetric_edges` |
| Weighted orientation aggregation (Eq. 9–10) | `task.aggregate_orientations` |
| Local hill-climbing with BDeu over `tril(S*)` | `fedcsl/csl/hill_climb.py`, `fedcsl/csl/bdeu.py` (replace `fedcsl_orient_local.m`) |
| **Uneven sample split (Eq. 11)** — the paper's core scenario | `partition_sizes(..., "unequal")` (= Guo's `split_dataset.m`) |

### Where the port deviates

| # | Paper | This Flower port | Why |
|---|---|---|---|
| 1 | Boundary tie-breaks defined on `>` | `correct_asymmetric_edges` keeps an edge when `score >= 0`; `aggregate_orientations` resolves a tie `A*(i,j) == A*(j,i) ≠ 0` as `Xi → Xj` (paper Eq. 10 keeps `Xi ← Xj` and Eq. 8 keeps only when `score > 0`). | Pre-existing `>=` vs `>` discrepancy; rarely triggered, but it can flip a single edge on exact ties. |
| 2 | Aggregation does not add an explicit global-acyclicity repair step. | A post-aggregation **cycle-breaking** pass (`_force_dag_by_cycle_breaking`) removes the weakest (lowest weighted-support) directed edge in each remaining cycle so the output is guaranteed acyclic (`is_dag = True`). | The honest comparison reports `MetricsDAG` over a strict DAG; without this a residual cycle could leak through. |
| 3 | Discrete benchmark datasets only. | Same discrete benchmarks **plus** an optional `simulation` path that **discretises** the continuous SEM output per-variable (`n-bins`, quantile) before HITON-PC. | Lets FedCSL run on the *same* generator FedDAG uses; FedCSL cannot consume continuous data (documented caveat above). |
| 4 | Evaluation: skeleton-based SHD + F1 (Guo et al. convention). | Reports **`MetricsDAG`** (SHD/TPR/FDR/FPR/F1/G-score, identical code to FedDAG); the original skeleton SHD/F1 is kept only as a *legacy* printout. | Single, shared metric so FedCSL and FedDAG numbers are directly comparable. |
| 5 | Benchmarks Child(20), Insurance(27), Alarm(37), Pigs(441), Gene(801). | `sachs`(11) / `child`(20) / `alarm`(37) ship with data caches, `pigs`(441) / `link`(724) ship with pre-generated ones, and any other bnlearn network (`insurance`, …) is loaded on demand. Only the first three are shared with the FedDAG harness. | The comparison set is the FedDAG-shared one; the large networks exist for scalability runs, not for the head-to-head. |
| 6 | `n` is the fixed **total** sample size (paper uses `n = 5000`). | `num-samples` is the **per-client average**; total = `num-samples × num-clients`. | Config framing that keeps equal-vs-unequal runs at the same overall data budget. |
| 7 | Algorithm described framework-agnostically; one CSL engine. | Realised as a Flower `ServerApp`/`ClientApp`, with Ray sized so `--max-parallel-clients` clients run concurrently. | Pure infrastructure; does not change the math, only wall-clock time. |

> The deviations are intentionally small and local. Items **1–2** are the only
> ones that can change the *output graph* (and only on edge ties / residual
> cycles); **3–7** are about scope, evaluation, and plumbing.

---

## DC-FNCD

Flower port of DC-FNCD ("Federated Nonlinear Causal Discovery via Divide-and-Conquer
Learning", Guo et al., KDD '26), following Guo's code `Code_DC_FNCD/dc_fncd_speed.py`
step by step. Code in `dc_fncd/`: `server_search.py` (search, no Flower),
`server_app.py` / `client_app.py` (Flower), `client_stats.py` (client maths),
`generate.py` (synthetic data, paper Appendix B).

DC-FNCD is run with `flwr run` only; it is not yet in `scripts/run_experiments.py`
or `bench_entrypoint.py`.

Generate data (IID or Non-IID, d variables, K clients):

```bash
python -m dc_fncd.generate --setting iid --d 20 --K 10 --seed 108 --out data/dc_fncd/iid_d20_K10_seed108
```

A data folder holds `B_true.txt` (true DAG), one `client_<k>.txt` per client
(comma-separated) and `metadata.json` (generator settings).

Run (use absolute paths; `num-supernodes` = number of clients in the data):

```bash
flwr run . --stream --federation-config "num-supernodes=10" --run-config "algorithm='dc-fncd' data-dir='C:/path/to/FedCSL-Flower/data/dc_fncd/iid_d20_K10_seed108' output-dir='C:/path/to/FedCSL-Flower/results/dc_fncd_out'"
```

Output in `output-dir`: `B_est.txt` (B_est[i, j] = 1 means i -> j) and `dc_fncd_result.txt`
(SHD, F1, TPR, FDR, CI tests, rounds, time).

Settings (`pyproject.toml`, defaults = paper Table 2; Guo's code defaults in brackets):
`dc-alpha` 0.05 (0.01), `n-frequencies` L 100 (200), `n-neighbors` k_nn 5 (15),
`n-permutations` B 200, `max-k` 3, `random-state` 123.

Batch mode (fewer Flower rounds; all off by default = one round per test, like Guo's code):

| Key | Values | What it does |
|---|---|---|
| `dc-batch` | `none` \| `parallel-c1` \| `parallel-c2` | phase 1: all variables search side by side, one test per variable per round. `parallel-c2` computes marginal tests in Guo's direction (recommended; same graph as `none` on 19/21 datasets in our laptop check) |
| `dc-anm-batch` | `false` \| `true` | phases 2 and 3: all ANM tests of a phase in one round (always the same result) |
| `dc-anm-one-round` | `false` \| `true` | phases 2 and 3 together in one round (needs `dc-anm-batch = true`) |
| `dc-marginal-cap` | `0` (off) \| N | all marginal tests first, at most N per round |

Tests: see [Tests](#tests).

---

## Tests

The tests need `pytest` (`pip install pytest`). Most of them compare the Python
code with saved outputs of the original MATLAB code (the "fixtures", see
[Python port](#python-port-no-matlab)). The fixtures are **not** in the
repository; point `FEDCSL_REFERENCE_DIR` to them:

```bash
$env:FEDCSL_REFERENCE_DIR = "<path>\fixtures\fedcsl"    # PowerShell
python -m pytest tests fedcsl_hd/tests -q -rs
```

- `tests/` — FedCSL: G² test, HITON-PC, client weight, hill climbing, offline vs Flower, partition, metrics.
- `fedcsl_hd/tests/` — FedCSL-HD: each stage, the pipeline, offline vs Flower.
- `tests/test_dc_fncd.py` — DC-FNCD: batch modes vs plain, marginal-test direction, round counts (no fixtures needed).

With the fixtures: **133 passed**. Without `FEDCSL_REFERENCE_DIR` the fixture
tests are skipped and only the pure-Python tests run.

---

## Project structure

```
FedCSL-Flower/
├── data/benchmarks/          # cached benchmark DAGs + data (shared with FedDAG)
├── fedcsl/                   # the Flower app + shared harness
│   ├── client_app.py         # HITON-PC (R1) + hill-climbing (R2), dispatches to FedCSL-HD
│   ├── server_app.py         # 2-round strategy + get_true_dag + MetricsDAG + save + timing
│   ├── task.py               # server-side aggregation (skeleton + orientation)
│   ├── offline.py            # run_fedcsl(): FedCSL without Flower (same result)
│   ├── config.py             # GLOBAL_DEFAULTS fallback layer
│   ├── csl/                  # Python ports: ci_tests, hiton_pc, calculate_weight, bdeu, hill_climb
│   ├── datasets/             # benchmarks.py, simulation.py, partition.py (+ discretise)
│   ├── evaluation.py         # MetricsDAG  (vendored from FedDAG)
│   └── metrics.py            # compute_h / is_dag  (vendored from FedDAG)
├── fedcsl_hd/                # FedCSL-HD (stages 1-4, Flower apps, tests) — see its README
├── dc_fncd/                  # DC-FNCD: Flower port of Guo's code, batch modes, data generator — see "DC-FNCD" above
├── scripts/
│   ├── run_experiments.py    # runner: CSV + ids + flwr run + metrics-from-npy + viz
│   ├── prepare_benchmark.py  # pre-build DAG/data caches for large benchmarks
│   ├── visualize_dag.py      # binary-DAG dashboard
│   ├── make_paper_data.py    # seeded paper datasets (Insurance, Alarm, Pigs)
│   ├── paper_child.py        # FedCSL paper setup (Eq. 11 split, 2-12 clients), both algorithms
│   └── structure_tests*.py   # small known graphs (collider / fork / chain)
├── bench_entrypoint.py       # Bechmarking-Suite contract (run / resources)
├── hpc/                      # Hydra/SLURM setup, jobs and env_setup.sh
├── tests/                    # pytest (FedCSL, DC-FNCD)
├── results/<machine>/        # generated: results.csv, experiments.csv, timing_summary.csv, timing/
├── models/<machine>/         # generated: dag_<id>.npy, test_<id>.npy, visualization_<id>.png
└── pyproject.toml
```




## Python port (no MATLAB)

FedCSL-Flower now runs fully in Python. The MATLAB functions the clients used
were replaced by Python implementations in `fedcsl/csl/`:

| Original MATLAB (Guo et al.) | Python                  | Step                      |
|-----------------------|--------------------------------|---------------------------|
| `my_g2test.m`         | `ci_tests.py`                  | G² independence test      |
| `HITONPC_G2_plus.m`   | `hiton_pc.py`                  | Round 1: neighbour sets   |
| `calculate_weight.m`  | `calculate_weight.py`          | Round 1: client weight    |
| `fedcsl_orient_local.m` (hill climbing + BDeu) | `bdeu.py`, `hill_climb.py` | Round 2: local orientation |

`client_app.py` calls these directly; MATLAB is no longer started.
The MATLAB version is kept on the `MATLAB-legacy` branch.

### Verification

Each function was compared with MATLAB's output on saved reference data
("fixtures": every client's inputs and outputs from MATLAB runs on Sachs/3,
Child/5 and Alarm/8 clients).

- G² test, HITON-PC, client weight, BDeu score: identical to MATLAB
  (scores within ~1e-11). (The BDeu check called MATLAB directly; that test was
  removed together with MATLAB.)
- Hill climbing (greedy, with tabu search as in the original MATLAB code):
  same moves as MATLAB until the first exact score tie. On ties, MATLAB's
  choice depends on its floating-point rounding, so an exact match is not
  possible. Final results with the Python version:

  | Dataset | SHD | F1     |
  |---------|-----|--------|
  | Sachs   | 3   | 0.8235 |
  | Child   | 1   | 0.9600 |
  | Alarm   | 6   | 0.8989 |

### Running the tests

See [Tests](#tests).

### Notes

- Server fix: round-2 client weights are now matched to clients by
  `client-idx` instead of reply order (before, weights could be swapped
  when clients finished in a different order; this affected earlier results).
- Benchmark data for Alarm/Child is sampled without a seed and cached in
  `data/benchmarks/`. If a cache file is missing, it is regenerated with
  different data. For reproducible data use `scripts/make_paper_data.py`
  (seeded).