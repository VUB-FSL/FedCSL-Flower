"""
matlab_bridge.py
----------------
Wrappers Python para las 3 funciones MATLAB que ejecutan los clientes en FedCSL:
  1. hiton_pc()          -> Step 1-1: vecinos causales de una variable
  2. calculate_weight()  -> Step 1-2: peso del cliente basado en p-values
  3. hill_climb()        -> Step 3:   orientación local con BDeu + hill-climbing

NOTAS:
- Una única instancia de MatlabBridge debe ser compartida entre todos los
  clientes simulados (Flower simulation). MATLAB engine no es thread-safe,
  por eso se usa un threading.Lock en cada llamada.
- En deployment real cada cliente tendría su propia instancia del engine.
  Esto es una limitación de la simulación con una única licencia MATLAB.
"""

import threading
import numpy as np
import matlab
import matlab.engine


class MatlabBridge:
    """
    Gestiona una sesión MATLAB engine compartida y expone las funciones
    MATLAB de FedCSL como métodos Python con tipos numpy.
    """

    def __init__(self, matlab_src_path: str):
        """
        Parámetros
        ----------
        matlab_src_path : str
            Ruta absoluta a la carpeta matlab_src/ del proyecto.
            Ejemplo: r"C:\\Users\\kamil\\...\\FedCSL-Flower\\matlab_src"
        """
        print("[MatlabBridge] Iniciando MATLAB engine (puede tardar ~15s)...")
        future_eng = matlab.engine.start_matlab(background=True)
        # Esperar a que el engine se inicialice (FutureResult)
        print("[MatlabBridge] Esperando a que MATLAB engine se inicialice...")
        self._eng = future_eng.result()
        self._lock = threading.Lock()

        # agregar todas las subcarpetas al path de MATLAB
        self._eng.addpath(self._eng.genpath(matlab_src_path), nargout=0)
        print(f"[MatlabBridge] Engine listo. Path: {matlab_src_path}")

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
