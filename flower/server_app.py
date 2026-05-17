"""flower/server_app.py — FedCSL
ServerApp con FedCSLStrategy custom.

FedCSL tiene exactamente 2 rondas:
  Ronda 1: recibe CN_mask + w_k de cada cliente
           → agrega Steps 1-3, 1-4, Step 2 → skeleton S*
  Ronda 2: recibe A_k (DAG local orientado) de cada cliente
           → agrega Eq. 9 + 10 → DAG final
"""

import numpy as np
from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    Context,
    Message,
    MessageType,
    MetricRecord,
    RecordDict,
)
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg, Strategy

from flower.task import (
    aggregate_neighbors,
    aggregate_orientations,
    build_tgs,
    correct_asymmetric_edges,
    evaluate_dag,
    load_data,
)

# ── ServerApp ─────────────────────────────────────────────────────────────────
app = ServerApp()


@app.main()
def main(grid: Grid, context: Context) -> None:
    """Orquesta las 2 rondas de FedCSL."""

    # leer config del pyproject.toml
    num_rounds = int(context.run_config["num-server-rounds"])   # debe ser 2
    alpha      = float(context.run_config["alpha"])
    max_k      = int(context.run_config["max-k"])
    n_clients  = int(context.run_config["n-clients"])

    _, ground_truth = load_data()
    n_vars = ground_truth.shape[0]

    strategy = FedCSLStrategy(
        n_vars=n_vars,
        n_clients=n_clients,
        alpha=alpha,
        max_k=max_k,
        ground_truth=ground_truth,
    )

    # ejecutar las 2 rondas
    result = strategy.start(
        grid=grid,
        initial_arrays=ArrayRecord([np.array([])]),
        num_rounds=num_rounds,
    )

    # mostrar resultados finales
    dag = strategy.get_dag()
    if dag is not None:
        metrics = evaluate_dag(dag, ground_truth)
        print("\n" + "=" * 60)
        print("RESULTADOS FedCSL-Flower")
        print("=" * 60)
        print(f"  SHD       = {metrics['SHD']}")
        print(f"  F1        = {metrics['F1']:.4f}")
        print(f"  Precision = {metrics['precision']:.4f}")
        print(f"  Recall    = {metrics['recall']:.4f}")
        print(f"  Tiempo    = {int(context.run_config.get('num-server-rounds', 2))} rondas")
        print("=" * 60)

# ══════════════════════════════════════════════════════════════════════════════
# FedCSLStrategy
# ══════════════════════════════════════════════════════════════════════════════

class FedCSLStrategy(Strategy):
    """
    Strategy custom para FedCSL.

    Hereda de Strategy (Flower 1.29) y sobrescribe configure_train
    y aggregate_train para las 2 rondas de FedCSL.
    """

    def __init__(self, n_vars, n_clients, alpha=0.01, max_k=3, ground_truth=None):
        super().__init__()
        self.n_vars       = n_vars
        self.n_clients    = n_clients
        self.alpha        = alpha
        self.max_k        = max_k
        self.ground_truth = ground_truth
        self._weights     = None
        self._skeleton    = None
        self._PCs         = None
        self._dag         = None

    # ── configure_train: qué mandamos a los clientes en cada ronda ────────────

    def configure_train(self, server_round, arrays, config, grid):
        node_ids = list(grid.get_node_ids())

        config["server-round"] = server_round
        config["round"]  = server_round
        config["alpha"]  = self.alpha
        config["max_k"]  = float(self.max_k)
        config["n_vars"] = float(self.n_vars)

        out_arrays = ArrayRecord([np.array([])]) if server_round == 1 \
                    else ArrayRecord([self._skeleton.astype(np.float32)])

        # En vez de _construct_messages, lo hacemos a mano:
        messages = []
        for nid in node_ids:
            content = RecordDict({
                "arrays": out_arrays,
                "config": ConfigRecord(config),
            })
            messages.append(Message(
                content=content,
                message_type=MessageType.TRAIN,
                dst_node_id=nid,
                group_id=str(server_round),
            ))
        return messages

    # ── aggregate_train: qué hacemos con las respuestas de los clientes ───────

    def aggregate_train(self, server_round, replies):
        if server_round == 1:
            return self._aggregate_round1(replies)
        else:
            return self._aggregate_round2(replies)

    # ── ronda 1 ───────────────────────────────────────────────────────────────

    def _aggregate_round1(self, replies) -> ArrayRecord:
        print(f"\n[Server R1] Agregando vecinos de {len(list(replies))} clientes...")

        PCs_all = []
        weights = []

        for result in replies:
            arrays  = result.content["arrays"].to_numpy_ndarrays()
            metrics = result.content["metrics"]
            cn_mask = arrays[0].reshape(self.n_vars, self.n_vars)

            w_k     = float(metrics["weight"])
            pc_k    = [
                set(np.where(cn_mask[i] > 0.5)[0].tolist())
                for i in range(self.n_vars)
            ]

            PCs_all.append(pc_k)
            weights.append(w_k) 

        W = np.array(weights)
        self._weights = W
        self._PCs     = PCs_all
        print(f"  [Server R1] Pesos: {np.round(W, 4)}")

        # Steps 1-3, 1-4, Step 2
        causal_adjs    = aggregate_neighbors(PCs_all, W, self.n_vars)
        TGS            = build_tgs(causal_adjs, self.n_vars)
        self._skeleton = correct_asymmetric_edges(TGS, W, PCs_all, self.n_vars, len(PCs_all))
        n_edges        = int(self._skeleton.sum() / 2)
        print(f"  [Server R1] Skeleton: {n_edges} edges")

        return ArrayRecord([self._skeleton.astype(np.float32)]), MetricRecord({"n_edges": float(n_edges)})



    # ── ronda 2 ───────────────────────────────────────────────────────────────

    def _aggregate_round2(self, replies):
        print(f"\n  [Server R2] Agregando orientaciones...")

        As = []
        for result in replies:
            arrays = result.content["arrays"].to_numpy_ndarrays()
            A_k    = arrays[0].reshape(self.n_vars, self.n_vars)
            As.append(A_k)
            
        self._dag = aggregate_orientations(As, self._weights)
        print(f"  [Server R2] DAG final: {int(self._dag.sum())} edges dirigidos")

        return ArrayRecord([self._dag.astype(np.float32)]), MetricRecord({"dag_edges": float(int(self._dag.sum()))})


    
    def configure_evaluate(self, server_round: int, arrays, config, grid):
        """FedCSL no usa evaluate en clientes."""
        return []

    def aggregate_evaluate(self, server_round: int, replies):
        """FedCSL no usa evaluate en clientes."""
        return None

    def summary(self) -> None:
        print("FedCSLStrategy — 2 rondas: Neighbor Learning + Orientation")


    # ── acceso al resultado ───────────────────────────────────────────────────

    def get_dag(self):
        return self._dag
    
