#!/bin/bash
# =============================================================================
# FedCSL-Flower — setup de entorno para Bechmarking-Suite en Hydra.
#
# Lo hace `source` el hpc/generic_job.pbs de Bechmarking-Suite (uno solo para
# todos los algoritmos) ANTES de invocar `python bench_entrypoint.py run ...`.
# A diferencia de hpc/hydra_env.pbs (uso manual del repo), este NO hace `cd`:
# el job genérico ya está en la carpeta de la corrida (OUTPUT_DIR), y
# bench_entrypoint.py corre flwr con cwd=raíz-del-repo por su cuenta. Aquí sólo:
#   - cargamos módulos + conda + MATLAB para que `python` sea el de fedcsl-env
#     y el motor MATLAB sea importable,
#   - aislamos Ray/Flower por job (tmpdir, HOME, puerto único de SuperLink).
# =============================================================================

export LC_ALL=C.UTF-8
export LANG=C.UTF-8

module purge
module load SciPy-bundle/2025.06-gfbf-2025a networkx/3.5-gfbf-2025a \
            scikit-learn/1.7.0-gfbf-2025a Miniconda3/23.9.0-0
module load MATLAB/2025b-r2 2>/dev/null || module load MATLAB 2>/dev/null \
    || echo "[WARN] No se pudo cargar un módulo MATLAB - revisa 'module avail MATLAB'"

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate fedcsl-env || true
_FEDCSL_BIN=$(conda env list | awk '/fedcsl-env[^_]/{print $NF}')/bin
export PATH="${_FEDCSL_BIN}:$PATH"

# conda activate puede pisar el LD_LIBRARY_PATH del módulo MATLAB -> reinyectar
# DESPUÉS de activar, derivando MATLAB_ROOT del binario `matlab` en PATH.
if command -v matlab >/dev/null 2>&1; then
    _MATLAB_ROOT="$(dirname "$(dirname "$(readlink -f "$(command -v matlab)")")")"
    export LD_LIBRARY_PATH="$_MATLAB_ROOT/bin/glnxa64:$_MATLAB_ROOT/extern/bin/glnxa64:$_MATLAB_ROOT/sys/os/glnxa64:${LD_LIBRARY_PATH:-}"
    export MATLAB_ROOT="$_MATLAB_ROOT"
fi

# ── Ray: ruta corta en /tmp (límite de 107 chars de los Unix sockets) ─────────
export RAY_TMPDIR="/tmp/r${SLURM_JOB_ID}"
export RAY_DISABLE_MEMORY_MONITOR=1
export RAY_NUM_CPUS="${SLURM_CPUS_PER_TASK:-8}"

# ── Flower: SuperLink aislado por job (tmpdir, HOME, puerto único) ────────────
export FLWR_HOME="/tmp/flwr_${SLURM_JOB_ID}"
export HOME="/tmp/home_${SLURM_JOB_ID}"
mkdir -p "$RAY_TMPDIR" "$FLWR_HOME" "$HOME"

# Puerto UNICO del SuperLink local por job (LA causa raíz del bug fedag/fedcsl:
# dos jobs en el mismo nodo reusaban el SuperLink -> "No module named 'matlab'").
# Rango 20000-29999 (FedDAG usa 30000-38999 -> no chocan).
export FLWR_LOCAL_CONTROL_API_PORT="$(( 20000 + SLURM_JOB_ID % 10000 ))"

# Flower >= 1.26 ya no trae "local-simulation" incorporado: vive en
# $FLWR_HOME/config.toml. Como $FLWR_HOME es nuevo por job, lo generamos.
cat > "$FLWR_HOME/config.toml" <<'EOF'
[superlink]
default = "local-simulation"

[superlink.local-simulation]
address = ":local:"
EOF

# ── Limpieza garantizada (preserva el log del SuperLink para depurar) ─────────
_fedcsl_bench_cleanup() {
    cp -f "$FLWR_HOME/local-superlink/superlink.log" \
        "logs/superlink_${SLURM_JOB_ID}.log" 2>/dev/null || true
    rm -rf "$RAY_TMPDIR" "$FLWR_HOME" "$HOME"
}
trap _fedcsl_bench_cleanup EXIT

echo "  [env_setup] FedCSL: fedcsl-env activado, FLWR port $FLWR_LOCAL_CONTROL_API_PORT"
python -c "
try:
    import matlab.engine
    print('  [env_setup] matlab.engine: OK')
except Exception as exc:
    print(f'  [env_setup] matlab.engine: NO DISPONIBLE -> {exc}')
"
