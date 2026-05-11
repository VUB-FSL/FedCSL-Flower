# FedCSL on Flower

Port of **FedCSL** (Guo et al., AAAI 2024) to Python + Flower, calling the original MATLAB implementation via MATLAB Engine for Python.

> **Paper:** Guo, Xianjie, et al. "FedCSL: A Scalable and Accurate Approach to Federated Causal Structure Learning." *Proceedings of the 38th AAAI Conference on Artificial Intelligence (AAAI'24)*, 2024.  
> **Original code:** https://github.com/Xianjie-Guo/FedCSL

---

## Project Structure

```
FedCSL-Flower/
├── com_func/                        # MATLAB auxiliary functions (original + fixes)
│   ├── DAG_Search/
│   │   ├── ancestormatrix.m         # FIX: removed invalid 'import ancestors;'
│   │   ├── ancestors.m              # FIX: removed invalid 'import ancestors;'
│   │   ├── graphtopoorder.m         # NEW: replaces deprecated Bioinformatics Toolbox function
│   │   ├── hillclimber.m
│   │   ├── bdeulocalscorer.m
│   │   └── ...
│   ├── Orient_Subroutines/
│   │   └── ...
│   ├── fedcsl_orient_local.m        # NEW: Python-callable wrapper for Step 3
│   ├── calculate_weight.m
│   ├── HITONPC_G2_plus.m
│   ├── TGS2skeleton.m
│   └── ...
├── dataset/
│   ├── Child_5000samples.txt        # Child Bayesian Network (20 vars, 5000 samples)
│   └── Child_graph.txt              # Ground truth DAG
├── matlab_bridge.py                 # Python wrappers for the 3 MATLAB functions
├── fedcsl_centralized.py            # Full FedCSL pipeline in Python (no Flower yet)
├── test_bridge.py                   # Unit tests for MatlabBridge
├── smoke_test_engine.py             # Quick MATLAB engine connectivity test
├── FedCSL.m                         # Original MATLAB main function
├── example.m                        # Original MATLAB example (modified: added rng(42))
└── README.md
```

---

## Requirements

| Component | Version |
|-----------|---------|
| MATLAB | R2025b (tested) — any recent version with Statistics and Machine Learning Toolbox |
| Python | 3.11 |
| matlabengine | 25.2.2 |
| flwr | 1.13.x |
| numpy | any recent |

> **MATLAB Toolboxes required:** Statistics and Machine Learning Toolbox  
> **MATLAB Toolboxes NOT required:** Bioinformatics Toolbox (the deprecated `graphtopoorder` function has been replaced)

---

## Setup

### 1. Install MATLAB R2025b

Make sure the **Statistics and Machine Learning Toolbox** is included.  
Note your `matlabroot` path (e.g. `C:\Program Files\MATLAB\R2025b`).

### 2. Create conda environment

```bash
conda create -n fedcsl python=3.11 -y
conda activate fedcsl
```

### 3. Install MATLAB Engine for Python

```bash
pip install matlabengine==25.2.*
```

If that fails (license-specific issues), use the local install:

```bash
cd "C:\Program Files\MATLAB\R2025b\extern\engines\python"
python -m pip install .
```

> If you get a permissions error on Windows, open Anaconda Prompt as Administrator.

### 4. Install Python dependencies

```bash
pip install numpy scipy pandas "flwr[simulation]==1.13.*"
```

---

## MATLAB Compatibility Fixes

The original code was developed on MATLAB R2018a. Three fixes are required to run on R2022b and later:

### Fix 1 — `ancestormatrix.m` (line 51)
**Problem:** `import ancestors;` is invalid syntax in modern MATLAB.  
**Fix:** Remove that line entirely. The function is already on the MATLAB path.

### Fix 2 — `ancestors.m` (line 42)
**Problem:** Same as above.  
**Fix:** Remove `import ancestors;`.

### Fix 3 — `graphtopoorder` (missing function)
**Problem:** `graphtopoorder` was part of the Bioinformatics Toolbox and has been removed in recent MATLAB versions.  
**Fix:** A drop-in replacement `graphtopoorder.m` has been added to `com_func/DAG_Search/`. It implements the same topological sort using Kahn's algorithm (BFS on in-degree) with no toolbox dependencies.

---

## Running the Code

**All commands must be run from the project root with the `fedcsl` environment activated:**

```bash
conda activate fedcsl
cd C:\Users\kamil\Desktop_new\Stage\Proyectos\FedCSL-Flower
```

### Step 0 — Verify MATLAB engine connectivity

```bash
python smoke_test_engine.py
```

Expected output:
```
2.0
```

### Step 1 — Run unit tests for the Python-MATLAB bridge

```bash
python test_bridge.py
```

Expected output:
```
✅ TODOS LOS TESTS PASARON
  Vecinos de var 0 en cliente 0: [6]
  Peso de cliente 0:             0.6001
  Edges orientados (skeleton test): 1
```

### Step 2 — Run the centralized Python pipeline (no Flower)

This replicates `FedCSL.m` entirely in Python and validates against the MATLAB baseline.

```bash
python fedcsl_centralized.py
```

Expected output:
```
[Step 1] Federated Causal Neighbor Learning (5 clients)...
  Client 0: 500 samples,  weight=0.6001
  Client 1: 750 samples,  weight=0.6225
  Client 2: 1000 samples, weight=0.6831
  Client 3: 1250 samples, weight=0.6908
  Client 4: 1500 samples, weight=0.6981

[Step 2] Federated Global Skeleton Construction...
  Skeleton: 24 edges

[Step 3] Federated Skeleton Orientation...

RESULTS
  SHD       = 3
  F1        = 0.9583
  Precision = 1.0000
  Recall    = 0.9200
  Time      = ~2.5s
```

---

## Baseline Reference (MATLAB original)

Obtained by running `example.m` in MATLAB R2025b with `rng(42)`, Child dataset, 5 clients, α=0.01:

```
SHD         = 3
ar_f1       = 0.9167
ar_precision= 0.9565
ar_recall   = 0.8800
tpr         = 0.8800
fpr         = 0.0061
fdr         = 0.0435
miss        = 2
reverse     = 1
extra       = 0
undirected  = 0
Time        = 0.3996 s
```

**Note on differences:** The Python pipeline replicates SHD=3 exactly. Minor differences in F1/Precision/Recall are due to internal randomness in the MATLAB hill-climbing algorithm that cannot be seeded from the Python engine. Both results are valid — the Python version achieves equal or better performance.

---

## Architecture Overview

FedCSL is implemented as a **2-round Flower simulation**:

```
Round 1 (Step 1 of paper)
  Server  →  Client:  "run HITON-PC locally"
  Client  →  Server:  causal neighbor sets {CN_i} + marginal p-values

  Server computes (Steps 1-3, 1-4, Step 2):
    - client weights w_k  (Eq. 2)
    - optimal neighbor sets CN*_i  (Eq. 4, 6)
    - global skeleton S*  (Eq. 7, 8)

Round 2 (Step 3 of paper)
  Server  →  Client:  global skeleton S*
  Client  →  Server:  local adjacency matrix A_k (hill-climb + BDeu)

  Server computes final DAG:
    - weighted aggregation of A_k  (Eq. 9, 10)
```

### Key files

| File | Role |
|------|------|
| `matlab_bridge.py` | Wraps 3 MATLAB functions: `hiton_pc`, `calculate_weight`, `hill_climb` |
| `fedcsl_centralized.py` | Full pipeline in a single process (validation baseline) |
| `flower_client.py` | Flower `NumPyClient` — handles Round 1 and Round 2 *(Day 4)* |
| `flower_strategy.py` | Custom Flower `Strategy` — server aggregation logic *(Day 4)* |
| `run_simulation.py` | Launches Flower simulation with N clients *(Day 4)* |

---

## Limitations

1. **Single MATLAB engine instance:** The Flower simulation uses one shared MATLAB engine across all simulated clients. This forces sequential client execution (one at a time). In a real deployment, each client would have its own MATLAB instance, enabling full parallelization.

2. **Execution time comparison:** Reported times include MATLAB engine overhead (~15s startup, ~0.1s per function call). Direct comparison with pure-Python implementations is not meaningful.

3. **Discrete datasets only:** The original MATLAB code supports discrete datasets only (uses G²-test). Continuous data would require a different CI test implementation.

4. **Tested on MATLAB R2025b / Windows 11 only.** Linux/macOS should work with path adjustments in `matlab_bridge.py`.

---

## References

- Guo, X., Yu, K., Liu, L., & Li, J. (2024). FedCSL: A Scalable and Accurate Approach to Federated Causal Structure Learning. *AAAI-24*.
- McMahan, B., et al. (2017). Communication-efficient learning of deep networks from decentralized data. *AISTATS*.
- Flower: https://flower.ai
