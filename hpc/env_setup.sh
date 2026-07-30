#!/bin/bash
# =============================================================================
# FedCSL-Flower — environment setup for Bechmarking-Suite on Hydra.
#
# `source`d by Bechmarking-Suite's hpc/generic_job.pbs (a single one for every
# algorithm) BEFORE invoking `python bench_entrypoint.py run ...`.
# Unlike hpc/hydra_env.pbs (manual use of the repo), this one does NOT `cd`:
# the generic job is already inside the run folder (OUTPUT_DIR), and
# bench_entrypoint.py runs flwr with cwd=repo-root on its own. Here we only:
#   - load modules + conda + MATLAB so that `python` is the fedcsl-env one and
#     the MATLAB engine is importable,
#   - isolate Ray/Flower per job (tmpdir, HOME, unique SuperLink port).
# =============================================================================

export LC_ALL=C.UTF-8
export LANG=C.UTF-8

module purge
module load SciPy-bundle/2025.06-gfbf-2025a networkx/3.5-gfbf-2025a \
            scikit-learn/1.7.0-gfbf-2025a Miniconda3/23.9.0-0
module load MATLAB/2025b-r2 2>/dev/null || module load MATLAB 2>/dev/null \
    || echo "[WARN] Could not load a MATLAB module - check 'module avail MATLAB'"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fedcsl-env || true
_FEDCSL_BIN=$(conda env list | awk '/fedcsl-env[^_]/{print $NF}')/bin
export PATH="${_FEDCSL_BIN}:$PATH"

# conda activate can clobber the MATLAB module's LD_LIBRARY_PATH -> re-inject it
# AFTER activating, deriving MATLAB_ROOT from the `matlab` binary on PATH.
if command -v matlab >/dev/null 2>&1; then
    _MATLAB_ROOT="$(dirname "$(dirname "$(readlink -f "$(command -v matlab)")")")"
    export LD_LIBRARY_PATH="$_MATLAB_ROOT/bin/glnxa64:$_MATLAB_ROOT/extern/bin/glnxa64:$_MATLAB_ROOT/sys/os/glnxa64:${LD_LIBRARY_PATH:-}"
    export MATLAB_ROOT="$_MATLAB_ROOT"
fi

# ── Ray: short path under /tmp (Unix sockets have a 107-char limit) ──────────
export RAY_TMPDIR="/tmp/r${SLURM_JOB_ID}"
export RAY_DISABLE_MEMORY_MONITOR=1
export RAY_NUM_CPUS="${SLURM_CPUS_PER_TASK:-8}"

# ── Flower: SuperLink isolated per job (tmpdir, HOME, unique port) ───────────
export FLWR_HOME="/tmp/flwr_${SLURM_JOB_ID}"
export HOME="/tmp/home_${SLURM_JOB_ID}"
mkdir -p "$RAY_TMPDIR" "$FLWR_HOME" "$HOME"

# UNIQUE port for the per-job local SuperLink (THE root cause of the
# fedag/fedcsl bug: two jobs on the same node reused the SuperLink ->
# "No module named 'matlab'"). Range 20000-29999 (FedDAG uses 30000-38999 ->
# no clashes).
export FLWR_LOCAL_CONTROL_API_PORT="$(( 20000 + SLURM_JOB_ID % 10000 ))"

# Flower >= 1.26 no longer ships "local-simulation" built in: it lives in
# $FLWR_HOME/config.toml. Since $FLWR_HOME is fresh per job, we generate it.
cat > "$FLWR_HOME/config.toml" <<'EOF'
[superlink]
default = "local-simulation"

[superlink.local-simulation]
address = ":local:"
EOF

# ── Guaranteed cleanup (keeps the SuperLink log for debugging) ───────────────
_fedcsl_bench_cleanup() {
    cp -f "$FLWR_HOME/local-superlink/superlink.log" \
        "logs/superlink_${SLURM_JOB_ID}.log" 2>/dev/null || true
    rm -rf "$RAY_TMPDIR" "$FLWR_HOME" "$HOME"
}
trap _fedcsl_bench_cleanup EXIT

echo "  [env_setup] FedCSL: fedcsl-env activated, FLWR port $FLWR_LOCAL_CONTROL_API_PORT"
python -c "
try:
    import matlab.engine
    print('  [env_setup] matlab.engine: OK')
except Exception as exc:
    print(f'  [env_setup] matlab.engine: NOT AVAILABLE -> {exc}')
"
