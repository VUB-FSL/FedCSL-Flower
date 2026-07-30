"""
matlab_bridge.py
----------------
Python wrappers for the 3 MATLAB functions the FedCSL clients execute:
  1. hiton_pc()          -> Step 1-1: causal neighbours of a variable
  2. calculate_weight()  -> Step 1-2: client weight derived from p-values
  3. hill_climb()        -> Step 3:   local orientation with BDeu + hill-climbing

NOTES:
- Each MatlabBridge instance wraps ONE MATLAB engine and owns its own
  threading.Lock (a MATLAB engine is not thread-safe within a single
  instance, but two distinct instances do not block each other).
- With a single MATLAB account/licence available, one shared instance is used
  by all simulated clients (the original behaviour): calls queue up on that
  single engine.
- With several MATLAB accounts/licences (several installations, each activated
  with a different account), MatlabEnginePool below can start one engine per
  account and spread the clients across them, allowing parallel instead of
  sequential execution.
"""

import os
import threading
import numpy as np
import matlab
import matlab.engine


class MatlabBridge:
    """
    Manages a shared MATLAB engine session and exposes FedCSL's MATLAB
    functions as Python methods with numpy types.
    """

    def __init__(self, matlab_src_path: str, matlab_root: str | None = None, label: str | None = None):
        """
        Parameters
        ----------
        matlab_src_path : str
            Absolute path to the project's matlab_src/ folder.
            Example: r"C:\\Users\\kamil\\...\\FedCSL-Flower\\matlab_src"
        matlab_root : str | None
            Path to the root folder of ONE specific MATLAB installation (the
            one activated with a given account/licence), e.g.
            r"C:\\Program Files\\MATLAB\\R2018a_account2". When given, that
            installation is used to start this particular engine (its bin/
            folder is prepended to PATH only during start-up).
            When None, the installation already on the system PATH is used
            (original behaviour, a single account/licence).
        label : str | None
            Human-readable name identifying this engine in the logs (e.g.
            "account2"). When None, it is derived from ``matlab_root``'s
            folder name, or "default" if no matlab_root was given.
        """
        self.label = label or (os.path.basename(matlab_root.rstrip("\\/")) if matlab_root else "default")

        print(
            f"[MatlabBridge:{self.label}] Starting MATLAB engine (may take ~15s)... "
            f"matlab_root={matlab_root or '(default from PATH)'}"
        )

        if matlab_root:
            bin_dir = os.path.join(matlab_root, "bin")
            if not os.path.isdir(bin_dir):
                raise FileNotFoundError(
                    f"[MatlabBridge] No 'bin' folder found inside matlab_root={matlab_root!r}"
                )
            # Prepended ONLY while this engine starts: the MATLAB subprocess
            # inherits the PATH in effect at that instant, so this selects the
            # right installation (and therefore the right account/licence)
            # without affecting engines already running or engines started
            # later with a different matlab_root.
            old_path = os.environ.get("PATH", "")
            os.environ["PATH"] = bin_dir + os.pathsep + old_path
            try:
                future_eng = matlab.engine.start_matlab(background=True)
                print(f"[MatlabBridge:{self.label}] Waiting for the MATLAB engine to initialise...")
                self._eng = future_eng.result()
            finally:
                os.environ["PATH"] = old_path
        else:
            future_eng = matlab.engine.start_matlab(background=True)
            print(f"[MatlabBridge:{self.label}] Waiting for the MATLAB engine to initialise...")
            self._eng = future_eng.result()

        self._lock = threading.Lock()

        # add every sub-folder to MATLAB's path
        self._eng.addpath(self._eng.genpath(matlab_src_path), nargout=0)

        # Real PID of the MATLAB process (confirms that each engine in the
        # pool is a distinct operating-system process).
        self.pid = int(self._eng.feature("getpid"))

        print(
            f"[MatlabBridge:{self.label}] Engine ready. pid={self.pid} "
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
        Learn the causal neighbours of a variable using HITON-PC + G2-test.

        Parameters
        ----------
        dataset    : array (n_samples, n_vars), discrete values starting at 1
        target_idx : index of the target variable (0-based in Python)
        alpha      : significance level for the CI tests
        max_k      : max conditioning-set size

        Returns
        -------
        pc     : 1D array of (0-based) indices of the causal neighbours found
        pvals  : 1D array of marginal p-values for this variable
                 (only the pairs (target, j) with j > target, same as FedCSL.m)
        """
        n_vars = dataset.shape[1]

        # MATLAB indexes from 1
        target_matlab = float(target_idx + 1)

        # ns = max value per column (number of states of each variable)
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

        # convert to numpy (0-based)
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
        Compute the client weight from its marginal p-values.
        Implements Eq. (1) and (2) of the paper.

        Parameters
        ----------
        p_values : 1D array with all of the client's marginal p-values
                   (concatenation of hiton_pc's pvals for i < j)
        alpha    : significance level

        Returns
        -------
        w : float, the client weight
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
        Orient the skeleton with hill-climbing + BDeu score (Step 3).
        Uses the fedcsl_orient_local.m wrapper.

        Parameters
        ----------
        dataset  : array (n_samples, n_vars), the client's local data
        skeleton : binary array (n_vars, n_vars), global skeleton S*

        Returns
        -------
        A : binary array (n_vars, n_vars), locally oriented DAG
        """
        # cpm = candidate parent matrix = tril(skeleton), as in FedCSL.m line 76
        cpm = np.tril(skeleton).astype(float)

        with self._lock:
            data_ml = matlab.double(dataset.tolist())
            cpm_ml = matlab.double(cpm.tolist())

            A_ml = self._eng.fedcsl_orient_local(data_ml, cpm_ml, nargout=1)

        return np.array(A_ml, dtype=float)

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------
    def quit(self):
        """Close the MATLAB session. Call at the end of the program."""
        self._eng.quit()
        print("[MatlabBridge] Engine closed.")


class MatlabEnginePool:
    """
    Pool of N MATLAB engines, one per available account/licence.

    Spreads Flower's simulated clients across several engines instead of
    funnelling them all through a single shared one. Because each
    MatlabBridge owns its own threading.Lock (an instance attribute), two
    clients assigned to different engines in the pool can run their MATLAB
    calls in PARALLEL; only clients that end up sharing the same engine are
    serialised against each other (when there are more clients than
    accounts/licences).

    Example with 3 accounts:
        pool = MatlabEnginePool(
            PROJECT_ROOT,
            matlab_roots=[
                r"C:\\Program Files\\MATLAB\\R2018a_account1",
                r"C:\\Program Files\\MATLAB\\R2018a_account2",
                r"C:\\Program Files\\MATLAB\\R2018a_account3",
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
            print(f"[MatlabEnginePool] Starting {label} ({i + 1}/{len(roots)}) (matlab_root={root or '(default)'})...")
            bridge = MatlabBridge(matlab_src_path, matlab_root=root, label=label)
            bridge.engine_idx = i  # engine index within the pool (round-robin), for logs/timing
            self._bridges.append(bridge)
        summary = ", ".join(f"engine{i}=pid:{b.pid}" for i, b in enumerate(self._bridges))
        print(f"[MatlabEnginePool] Pool ready with {len(self._bridges)} engine(s): {summary}")

    def __len__(self) -> int:
        return len(self._bridges)

    def get(self, client_idx: int) -> MatlabBridge:
        """Return the engine assigned to ``client_idx`` by round-robin."""
        return self._bridges[client_idx % len(self._bridges)]

    def quit(self):
        """Close every MATLAB session in the pool."""
        for bridge in self._bridges:
            bridge.quit()
