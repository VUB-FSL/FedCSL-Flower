"""
matlab_bridge.py
----------------
Wrappers Python para las 3 funciones MATLAB que ejecutan los clientes en FedCSL:
  1. hiton_pc()          -> Step 1-1: vecinos causales de una variable
  2. calculate_weight()  -> Step 1-2: peso del cliente basado en p-values
  3. hill_climb()        -> Step 3:   orientación local con BDeu + hill-climbing

NOTAS:
- Cada instancia de MatlabBridge envuelve UN engine MATLAB y tiene su propio
  threading.Lock (MATLAB engine no es thread-safe dentro de una misma
  instancia, pero dos instancias distintas no se bloquean entre sí).
- Si solo hay una cuenta/licencia MATLAB disponible, se usa una única
  instancia compartida por todos los clientes simulados (comportamiento
  original): las llamadas quedan en cola sobre ese único engine.
- Si hay varias cuentas/licencias MATLAB (varias instalaciones, cada una
  activada con una cuenta distinta), se puede usar MatlabEnginePool más
  abajo para arrancar un engine por cuenta y repartir los clientes entre
  ellos, permitiendo ejecución en paralelo en vez de secuencial.
"""

import os
import threading
import numpy as np
import matlab
import matlab.engine


class MatlabBridge:
    """
    Gestiona una sesión MATLAB engine compartida y expone las funciones
    MATLAB de FedCSL como métodos Python con tipos numpy.
    """

    def __init__(self, matlab_src_path: str, matlab_root: str | None = None, label: str | None = None):
        """
        Parámetros
        ----------
        matlab_src_path : str
            Ruta absoluta a la carpeta matlab_src/ del proyecto.
            Ejemplo: r"C:\\Users\\kamil\\...\\FedCSL-Flower\\matlab_src"
        matlab_root : str | None
            Ruta a la carpeta raíz de UNA instalación de MATLAB concreta
            (la que esté activada con una cuenta/licencia específica), p.ej.
            r"C:\\Program Files\\MATLAB\\R2018a_cuenta2". Si se indica, esa
            instalación se usa para arrancar este engine en particular
            (prepende su carpeta bin/ al PATH solo durante el arranque).
            Si es None, se usa la instalación que ya esté en el PATH del
            sistema (comportamiento original, una sola cuenta/licencia).
        label : str | None
            Nombre legible para identificar este engine en los logs (p.ej.
            "cuenta2"). Si es None, se deriva del nombre de carpeta de
            ``matlab_root``, o "default" si no se indicó matlab_root.
        """
        self.label = label or (os.path.basename(matlab_root.rstrip("\\/")) if matlab_root else "default")

        print(
            f"[MatlabBridge:{self.label}] Iniciando MATLAB engine (puede tardar ~15s)... "
            f"matlab_root={matlab_root or '(default del PATH)'}"
        )

        if matlab_root:
            bin_dir = os.path.join(matlab_root, "bin")
            if not os.path.isdir(bin_dir):
                raise FileNotFoundError(
                    f"[MatlabBridge] No se encontró 'bin' dentro de matlab_root={matlab_root!r}"
                )
            # Se prepende SOLO durante el arranque de este engine: el
            # subproceso de MATLAB hereda el PATH vigente en ese instante,
            # así que esto selecciona la instalación (y por tanto la cuenta/
            # licencia) correcta sin afectar a otros engines ya arrancados
            # o que se arranquen después con otro matlab_root.
            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = bin_dir + os.pathsep + old_path
            try:
                future_eng = matlab.engine.start_matlab(background=True)
                print(f"[MatlabBridge:{self.label}] Esperando a que MATLAB engine se inicialice...")
                self._eng = future_eng.result()
            finally:
                os.environ["PATH"] = old_path
        else:
            future_eng = matlab.engine.start_matlab(background=True)
            print(f"[MatlabBridge:{self.label}] Esperando a que MATLAB engine se inicialice...")
            self._eng = future_eng.result()

        self._lock = threading.Lock()

        # agregar todas las subcarpetas al path de MATLAB
        self._eng.addpath(self._eng.genpath(matlab_src_path), nargout=0)

        # PID real del proceso MATLAB (sirve para confirmar que cada engine
        # del pool es un proceso del sistema operativo distinto).
        self.pid = int(self._eng.feature("getpid"))

        print(
            f"[MatlabBridge:{self.label}] Engine listo. pid={self.pid} "
            f"matlab_root={matlab_root or '(default)'} src_path={matlab_src_path}"
        )

    # ------------------------------------------------------------------
    # Step 1-1
    # ------------------------------------------------------------------
    def hiton_pc(
        self,
        dataset: np.ndarray,
        target_idx: int,
        alpha: float = 0.01,
        max_k: int = 3,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Aprende los vecinos causales de una variable usando HITON-PC + G2-test.

        Parámetros
        ----------
        dataset    : array (n_samples, n_vars), valores discretos empezando en 1
        target_idx : índice de la variable objetivo (0-based en Python)
        alpha      : nivel de significancia para los CI tests
        max_k      : máximo tamaño del conditioning set

        Retorna
        -------
        pc     : array 1D de índices (0-based) de vecinos causales encontrados
        pvals  : array 1D de p-values marginales para esta variable
                 (solo los pares (target, j) con j > target, igual que FedCSL.m)
        """
        n_vars = dataset.shape[1]

        # MATLAB indexa desde 1
        target_matlab = float(target_idx + 1)

        # ns = valores máximos por columna (número de estados de cada variable)
        ns = dataset.max(axis=0).astype(float).tolist()

        with self._lock:
            data_ml = matlab.double(dataset.tolist())
            ns_ml = matlab.double(ns)

            pc_ml, pvals_ml, _, _, _ = self._eng.HITONPC_G2_plus(
                data_ml,
                target_matlab,
                alpha,
                ns_ml,
                float(n_vars),
                float(max_k),
                nargout=5,
            )

        # convertir a numpy (0-based)
        pc = np.array(pc_ml, dtype=float).flatten().astype(int) - 1
        pvals = np.array(pvals_ml, dtype=float).flatten()

        return pc, pvals

    # ------------------------------------------------------------------
    # Step 1-2
    # ------------------------------------------------------------------
    def calculate_weight(
        self,
        p_values: np.ndarray,
        alpha: float = 0.01,
    ) -> float:
        """
        Calcula el peso del cliente a partir de sus p-values marginales.
        Implementa la Eq. (1) y (2) del paper.

        Parámetros
        ----------
        p_values : array 1D con todos los p-values marginales del cliente
                   (concatenación de pvals de hiton_pc para i < j)
        alpha    : nivel de significancia

        Retorna
        -------
        w : float, peso del cliente
        """
        with self._lock:
            pv_ml = matlab.double(p_values.tolist())
            w = self._eng.calculate_weight(pv_ml, alpha, nargout=1)

        return float(w)

    # ------------------------------------------------------------------
    # Step 3
    # ------------------------------------------------------------------
    def hill_climb(
        self,
        dataset: np.ndarray,
        skeleton: np.ndarray,
    ) -> np.ndarray:
        """
        Orienta el skeleton con hill-climbing + BDeu score (Step 3).
        Usa el wrapper fedcsl_orient_local.m

        Parámetros
        ----------
        dataset  : array (n_samples, n_vars), datos locales del cliente
        skeleton : array (n_vars, n_vars) binario, skeleton global S*

        Retorna
        -------
        A : array (n_vars, n_vars) binario, DAG local orientado
        """
        # cpm = candidate parent matrix = tril(skeleton), como en FedCSL.m línea 76
        cpm = np.tril(skeleton).astype(float)

        with self._lock:
            data_ml = matlab.double(dataset.tolist())
            cpm_ml = matlab.double(cpm.tolist())

            A_ml = self._eng.fedcsl_orient_local(data_ml, cpm_ml, nargout=1)

        return np.array(A_ml, dtype=float)

    # ------------------------------------------------------------------
    # Utilidad
    # ------------------------------------------------------------------
    def quit(self):
        """Cierra la sesión MATLAB. Llamar al final del programa."""
        self._eng.quit()
        print("[MatlabBridge] Engine cerrado.")


class MatlabEnginePool:
    """
    Pool de N engines MATLAB, uno por cuenta/licencia disponible.

    Permite repartir los clientes simulados de Flower entre varios engines
    en vez de forzarlos todos por un único engine compartido. Como cada
    MatlabBridge tiene su propio threading.Lock (atributo de instancia), dos
    clientes asignados a engines distintos del pool pueden ejecutar sus
    llamadas MATLAB en PARALELO; solo se serializan entre sí los clientes
    que terminan compartiendo el mismo engine (cuando hay más clientes que
    cuentas/licencias).

    Ejemplo con 3 cuentas:
        pool = MatlabEnginePool(
            PROJECT_ROOT,
            matlab_roots=[
                r"C:\\Program Files\\MATLAB\\R2018a_cuenta1",
                r"C:\\Program Files\\MATLAB\\R2018a_cuenta2",
                r"C:\\Program Files\\MATLAB\\R2018a_cuenta3",
            ],
        )
        bridge = pool.get(client_idx)   # round-robin: client_idx % 3
    """

    def __init__(self, matlab_src_path: str, matlab_roots: list[str] | None = None):
        roots = matlab_roots if matlab_roots else [None]
        self._bridges: list[MatlabBridge] = []
        for i, root in enumerate(roots):
            acc_label = os.path.basename(root.rstrip("\\/")) if root else "default"
            label = f"engine{i}:{acc_label}"
            print(f"[MatlabEnginePool] Arrancando {label} ({i + 1}/{len(roots)}) (matlab_root={root or '(default)'})...")
            bridge = MatlabBridge(matlab_src_path, matlab_root=root, label=label)
            bridge.engine_idx = i  # índice de engine dentro del pool (round-robin), para logs/timing
            self._bridges.append(bridge)
        resumen = ", ".join(f"engine{i}=pid:{b.pid}" for i, b in enumerate(self._bridges))
        print(f"[MatlabEnginePool] Pool listo con {len(self._bridges)} engine(s): {resumen}")

    def __len__(self) -> int:
        return len(self._bridges)

    def get(self, client_idx: int) -> MatlabBridge:
        """Devuelve el engine asignado a ``client_idx`` por round-robin."""
        return self._bridges[client_idx % len(self._bridges)]

    def quit(self):
        """Cierra todas las sesiones MATLAB del pool."""
        for bridge in self._bridges:
            bridge.quit()
