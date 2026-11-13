# FedCSL-HD

Python implementation of **FedCSL-HD**, federated causal structure learning for
high-dimensional data:

> Ding et al., *Federated Causal Structure Learning with High-Dimensional Data*,
> NNICE 2025. DOI: 10.1109/NNICE64954.2025.11064338

FedCSL-HD uses a divide-and-conquer strategy: the variables are split into
clusters that all clients agree on, a skeleton is learned inside each cluster,
the cluster skeletons are joined into one global skeleton, and the edges are
oriented. At every step the server combines the clients' results with a vote
weighted by `W = log(n_samples)` of each client.

No reference implementation of the paper is available, so this code was written
from the paper's description. Where the paper is underspecified, the choices made
are listed below.

**Status:** all four stages are implemented twice: as an in-process simulation
(all clients in one Python process, `pipeline.py`) and as a Flower app
(`server_app.py`, `client_app.py`). Both give identical results on the same
client data.

## Stages

| Stage | File | What it does |
|---|---|---|
| 1. Unified clusters | `stage1.py` | Each client clusters the variables (PEF partition step, Gu & Zhou 2020); the server combines the clusterings with a weighted vote per pair of variables (Eq. 1). |
| 2. Cluster skeletons | `stage2.py`, `pc.py` | PC algorithm level by level (levels 0 to `max_sx` = 3) inside each cluster; after each level the server merges the clients' skeletons with a weighted vote (Eq. 2). |
| 3. Global skeleton | `stage3.py` | Finds boundary points (variables with neighbours in another cluster) with HITON-PC, adds the edges between clusters, and repairs conflicting edges using separating sets. |
| 4. Orientation | `stage4.py` | Each client orients the global skeleton with hill climbing (BDeu); the server keeps, per edge, the direction with the higher weighted vote. |

Shared code: `aggregate_server.py` (client weight, weighted vote). Stages 3 and 4
reuse `hiton_pc` and `hill_climb` from `fedcsl/csl/` (the FedCSL Python port).

## Usage

```python
from fedcsl_hd.pipeline import run_fedcsl_hd

# client_data: list of (n_samples, n_vars) integer arrays, one per client, values 0-based
dag, clusters = run_fedcsl_hd(client_data)
# dag[u, v] == True means u -> v
```

Parameters of `run_fedcsl_hd`:

| Parameter | Default | Meaning |
|---|---|---|
| `clustering` | `"auto"` | `"auto"`: no clustering up to `min_vars` variables, PEF above; `"pef"`: always PEF; `"none"`: one cluster with all variables |
| `min_vars` | 25 | threshold for `"auto"` |
| `k_max` | 20 | maximum number of clusters for PEF (can be tuned) |
| `alpha` | 0.01 | significance level of the G² tests (stages 2 and 3) |
| `max_sx` | 3 | last PC level in stage 2 (paper, citing Huang & Zhou 2022) |
| `max_k` | 3 | largest conditioning set in HITON-PC (stage 3) |

Each stage can also be run on its own (`run_stage1` ... `run_stage4`); the output
of one stage is the input of the next.

## Flower

FedCSL-HD runs in the same Flower project as FedCSL. The config key `algorithm`
(`"fedcsl"` by default, or `"fedcsl-hd"`) decides which algorithm the apps in
`fedcsl/` run; FedCSL itself is unchanged.

```
flwr run . --run-config "algorithm='fedcsl-hd'" --federation-config "num-supernodes=5" --stream
flwr run . --run-config "algorithm='fedcsl-hd' dataset='alarm' num-clients=8" --federation-config "num-supernodes=8" --stream
```

The experiment runner and the Benchmarking-Suite entry point accept the same
choice: `python scripts/run_experiments.py --algorithm fedcsl-hd ...` (plus
`--clustering`, `--min-vars`, `--k-max`, `--max-sx`), and `"algorithm": "fedcsl-hd"`
in the `extra` of a `bench_entrypoint.py` spec.

`num-supernodes` must equal `num-clients`. FedCSL-HD settings in `pyproject.toml`:
`clustering`, `min-vars`, `k-max`, `max-sx` (same meaning as above), plus the
shared `alpha` and `max-k`.

Every step that needs client data is one round; the server sends the stage name
in the config:

| Round(s) | Clients | Server |
|---|---|---|
| `stage1` (only with clustering) | PEF clustering → labels | unified clusters |
| `stage2`, one per PC level | one PC level → skeleton | weighted vote |
| `stage3-hiton` | HITON-PC on the candidates → neighbours | boundary points |
| `stage3-skeleton` | client global skeleton | vote → agreed edges + conflicts |
| `stage3-conflict` | vote per conflicting pair | global skeleton |
| `stage4` | hill climbing → DAG | vote per direction → final DAG |

The separating sets (stage 2, extended by HITON-PC) and the HITON-PC neighbour
sets stay on the clients, in Flower's `context.state` (stored as JSON text,
`state_utils.py`); the separating sets never leave the client. At the end the
server prints the metrics (`MetricsDAG`, same code as FedCSL) and saves
`dag_final.npy` / `test.npy` in `output-dir`.

**Check:** `tests/test_offline_vs_flower.py` runs the offline version on the
same client data as the Flower runs (fixtures `child_5`, `alarm_8`); the printed
clusters, skeletons and final metrics are identical to the Flower output.

| Dataset | Clients | Clustering | SHD | F1 | FedCSL (SHD / F1) |
|---|---|---|---|---|---|
| Child | 5 | none (20 vars) | 1 | 0.9600 | 1 / 0.9600 |
| Alarm | 8 | PEF, 9 clusters | 10 | 0.8471 | 6 / 0.8989 |

On Alarm, 7 true edges between clusters are still missing after stage 3 (see
the known limitation below), which explains most of the gap to FedCSL. Fewer,
larger clusters (lower `k-max`) may reduce it.

**Paper setup (Pigs).** FedCSL-HD paper setting: 5000 samples, uneven split,
3 / 5 / 8 / 12 clients, data sampled with `scripts/make_paper_data.py` (seeds
42-46, mean [min-max]; run with `scripts/paper_child.py`):

| Clients | SHD | Paper Fig. 4 (read by eye) |
|---|---|---|
| 3 | 1.4 [0-4] | ~5 |
| 5 | 1.0 [0-4] | ~5 |
| 8 | 3.4 [1-7] | ~8 |
| 12 | 3.8 [1-7] | ~10 |

F1 >= 0.99 everywhere, as in the paper. The paper's other datasets (Child10,
Alarm10, HailFinder10, Gene) were not available.

## Runtime

The paper reports FedCSL-HD as faster than FedCSL (Table I). In this
implementation it is not. Per-stage time on Pigs (seed 42, 12 clients, all
clients in one process, so times add up over clients):

| Stage | Before stage 1 speed-up | After |
|---|---|---|
| 1 clusters | 2155 s | 34 s |
| 2 PC per cluster | 151 s | 117 s |
| 3 global skeleton | 384 s | 298 s |
| 4 orientation | 69 s | 56 s |
| **FedCSL-HD total** | **2759 s** | **505 s** |
| FedCSL total (same run) | 558 s | 429 s |

Stage 1 was dominated by the pairwise NMI distance (one sklearn call per pair of
variables per client); it now uses `fast_mutual_info_distance` (see below), with
identical clusters and results. FedCSL-HD is still about 1.2x slower than
FedCSL: stage 3 runs HITON-PC on most variables, i.e. a large part of FedCSL's
own work. The paper mentions a "parallel strategy" but does not describe it, so
it is not implemented. Differences between the two runs in stages 2-4 and in
FedCSL (code unchanged) are normal timing variation of the machine.

## Implementation choices (not specified in the paper)

- **Stage 1, distance:** PEF uses `1 - |correlation|` (continuous data). For
  discrete data we use `1 - normalized mutual information`. It is computed by
  `fast_mutual_info_distance`: the same formula and special cases as sklearn's
  `normalized_mutual_info_score` (bit-identical results), but each variable's
  entropy is computed once and each pair needs one `np.bincount`, which is about
  50x faster. The sklearn version (`mutual_info_distance`) is kept for reference.
- **Stage 1, small graphs:** with fewer than 20 variables, PEF's rules put every
  variable in its own cluster, so stage 2 finds no edges. Hence the `"auto"`
  mode (no clustering up to 25 variables).
- **Stage 1, grouping after the vote:** variables are visited in order; each
  unassigned variable starts a cluster with all unassigned variables it has a
  positive vote with. The result can depend on the variable order.
- **Stage 3, boundary vote:** a client votes +W if at least one neighbour of the
  candidate is in another cluster.
- **Stage 3, client global skeleton:** stage 2 skeleton plus the rows of the
  boundary points (their HITON-PC neighbours).
- **Stage 3, conflict repair:** neighbours of a non-boundary variable are its
  stage 2 neighbours; separating sets come from HITON-PC, otherwise from stage 2;
  no separating set means the edge is kept.
- **Stage 4:** only skeleton edges are oriented; an edge no client kept after
  hill climbing is dropped; ties go to v -> u (as in the paper); cycles created
  by the vote are detected (`is_dag`) but not repaired.

## Known limitation

Only variables with at least 2 neighbours inside their cluster are checked as
boundary points (paper's rule). An edge between clusters that starts at a
variable with a single neighbour in its cluster is therefore never found.

Example (`scripts/structure_tests.py`): a chain A-B-C-D-E with the clusters
forced to [A, B, C] | [D, E]. FedCSL finds the edge C-D, FedCSL-HD misses it in
5 / 5 runs. Both have the same SHD (4), so SHD alone does not show this.

## Tests

```
$env:FEDCSL_REFERENCE_DIR = "<path>\fixtures\fedcsl"
python -m pytest fedcsl_hd/tests -v -s
```

Without `FEDCSL_REFERENCE_DIR`, the fixture tests (Sachs, offline vs Flower) are skipped. The tests check
each function on hand-made inputs, simulated data with known structure
(including an edge between clusters that only stage 3 can find), and the Sachs
benchmark through all four stages. `test_stage1.py` also checks that
`fast_mutual_info_distance` gives exactly sklearn's values and the same clusters.
With the fixtures: 40 passed.

Result on Sachs (3 clients, default settings): 17 arrows found, all on true
edges, 14 with the correct direction and 3 reversed, no cycle.
