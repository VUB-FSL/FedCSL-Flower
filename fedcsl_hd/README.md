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

## Implementation choices (not specified in the paper)

- **Stage 1, distance:** PEF uses `1 - |correlation|` (continuous data). For
  discrete data we use `1 - normalized mutual information`.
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

## Tests

```
$env:FEDCSL_REFERENCE_DIR = "<path>\fixtures\fedcsl"
python -m pytest fedcsl_hd/tests -v -s
```

Without `FEDCSL_REFERENCE_DIR`, the fixture tests (Sachs, offline vs Flower) are skipped. The tests check
each function on hand-made inputs, simulated data with known structure
(including an edge between clusters that only stage 3 can find), and the Sachs
benchmark through all four stages.

Result on Sachs (3 clients, default settings): 17 arrows found, all on true
edges, 14 with the correct direction and 3 reversed, no cycle.
