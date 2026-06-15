# FedCSL — Federated Causal Structure Learning with Flower (+ MATLAB)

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

> **v2.0** integrates the **same benchmark/simulation data pipeline, partition
> and metrics as [FedDAG-Flower](../FedDAG-Flower)** so the two methods can be
> compared on the same footing (see [Honest comparison](#honest-comparison-with-feddag)).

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

# 3. MATLAB Engine API for Python — NOT a pip package. Install from your MATLAB:
#    cd "<matlabroot>\extern\engines\python"  &&  python setup.py install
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
  --run-config "dataset=child num-clients=5 num-samples=6000 partition-scheme=unequal"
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
flwr run . --stream --run-config "dataset=child partition-scheme=unequal ..."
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
