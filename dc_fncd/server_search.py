"""dc_fncd/server_search.py - DC-FNCD server logic (no Flower).

The server has no data. It runs the search of DC-FNCD and, every time it needs a
statistic, calls ask_clients(request). ask_clients sends the request to every client
and returns their replies SORTED BY CLIENT INDEX (0, 1, ..., K-1): Guo adds the clients
up in that order, and a different order can change the last digits of a p-value.

Follows Guo's IntegratedFederatedCausalDiscovery + PrivacyPreservingServer
(Code_DC_FNCD/dc_fncd_speed.py) step by step:
  phase 1: PC set of every variable (marginal tests, then conditioning sets up to max_k)
  phase 2: symmetric edges kept; an asymmetric edge is kept if max/min ANM statistic > 2
  phase 3: every edge oriented by ANM (smaller statistic = causal direction)

Plain port: one request (= one Flower round) per statistic. CI tests found in the
server cache need no request.
"""

from itertools import combinations

import numpy as np

TAU = 2  # phase 2: keep an asymmetric edge if max/min ANM statistic > TAU (hard-coded in Guo's code)


class DCFNCDSearch:

    def __init__(self, ask_clients, n_vars, alpha, max_k, n_permutations):
        self.ask_clients = ask_clients
        self.n_vars = n_vars
        self.alpha = alpha
        self.max_k = max_k
        self.n_permutations = n_permutations

        self.ci_cache = {}      # (min(X,Y), max(X,Y), sorted Z) -> (p-value, statistic, independent)
        self.n_ci_tests = 0     # counted like Guo: cached tests included
        self.n_requests = 0     # requests actually sent (= rounds in the plain port)

    # ------------------------------------------------------------------
    # Statistics from the client replies
    # ------------------------------------------------------------------

    def _ask(self, request):
        self.n_requests += 1
        return self.ask_clients(request)

    def ci_test(self, var_x, var_y, var_z):
        """Federated CI test of X and Y given Z -> (p-value, statistic, independent)."""
        # Guo's cache key: (X, Y, Z) and (Y, X, Z) are the same entry
        z_key = tuple(sorted(var_z))
        key = (min(var_x, var_y), max(var_x, var_y), z_key)
        if key in self.ci_cache:
            return self.ci_cache[key]

        replies = self._ask({"type": "ci", "x": var_x, "y": var_y, "z": list(var_z)})

        n_total = 0
        for r in replies:
            n_total += r["n_samples"]

        # weighted average of the client CF values (same order and formula as Guo)
        n_freq = len(replies[0]["phi_x_real"])
        phi_x = np.zeros(n_freq, dtype=complex)
        phi_y = np.zeros(n_freq, dtype=complex)
        phi_xy = np.zeros(n_freq, dtype=complex)
        for r in replies:
            w = r["n_samples"] / n_total
            phi_x += w * (r["phi_x_real"] + 1j * r["phi_x_imag"])
            phi_y += w * (r["phi_y_real"] + 1j * r["phi_y_imag"])
            phi_xy += w * (r["phi_xy_real"] + 1j * r["phi_xy_imag"])

        delta = phi_xy - phi_x * phi_y
        statistic = n_total * np.mean(np.abs(delta) ** 2)

        # permutation test: the same statistic with permuted Y
        phi_xy_perm = np.zeros((self.n_permutations, n_freq), dtype=complex)
        for r in replies:
            w = r["n_samples"] / n_total
            phi_xy_perm += w * (r["perm_xy_real"] + 1j * r["perm_xy_imag"])
        delta_perm = phi_xy_perm - phi_x * phi_y
        perm_statistics = n_total * np.mean(np.abs(delta_perm) ** 2, axis=1)
        p_value = float((np.sum(perm_statistics >= statistic) + 1) / (self.n_permutations + 1))

        result = (p_value, statistic, p_value > self.alpha)
        self.ci_cache[key] = result
        return result

    def anm_statistic(self, cause, effect):
        """Federated ANM statistic of cause -> effect (smaller = more likely causal)."""
        replies = self._ask({"type": "anm", "cause": cause, "effect": effect})

        n_total = 0
        for r in replies:
            n_total += r["n_samples"]

        n_freq = len(replies[0]["phi_res_real"])
        phi_res = np.zeros(n_freq, dtype=complex)
        phi_cause = np.zeros(n_freq, dtype=complex)
        phi_joint = np.zeros(n_freq, dtype=complex)
        for r in replies:
            w = r["n_samples"] / n_total
            phi_res += w * (r["phi_res_real"] + 1j * r["phi_res_imag"])
            phi_cause += w * (r["phi_cause_real"] + 1j * r["phi_cause_imag"])
            phi_joint += w * (r["phi_joint_real"] + 1j * r["phi_joint_imag"])

        delta = phi_joint - phi_res * phi_cause
        return n_total * np.mean(np.abs(delta) ** 2)

    # ------------------------------------------------------------------
    # Phase 1: PC set of every variable
    # ------------------------------------------------------------------

    def learn_pc(self, target):
        """PC set of `target` (Guo's _learn_pc, same order and same break rules)."""
        cpc = []
        dep = {}
        sepset = {}
        for i in range(self.n_vars):
            sepset[i] = []

        # marginal tests
        for i in range(self.n_vars):
            if i == target:
                continue
            self.n_ci_tests += 1
            p_value, stat, independent = self.ci_test(i, target, [])
            if not independent:
                cpc.append(i)
                dep[i] = stat

        if not cpc:
            return [], sepset

        # strongest dependence first
        var_order = sorted(cpc, key=lambda v: dep.get(v, 0), reverse=True)

        pc = []
        for Y in var_order:
            pc.append(Y)
            pc_tmp = pc.copy()
            last_break = False

            for X in reversed(pc):
                can_pc = [v for v in pc_tmp if v != X]
                found = False

                for size in range(min(len(can_pc) + 1, self.max_k + 1)):
                    for Z in combinations(can_pc, size):
                        Z = list(Z)
                        if X != Y and Y not in Z:
                            continue
                        if not Z:
                            continue

                        self.n_ci_tests += 1
                        p_value, stat, independent = self.ci_test(X, target, Z)
                        if independent:
                            pc_tmp = can_pc
                            sepset[X] = Z
                            found = True
                            if X == Y:
                                last_break = True
                            break

                    if found:
                        break
                    if last_break:
                        break

                if last_break:
                    break

            pc = pc_tmp

        return pc, sepset

    # ------------------------------------------------------------------
    # Phase 2: merge the PC sets into a skeleton
    # ------------------------------------------------------------------

    def merge_skeleton(self, pc_results):
        p = self.n_vars
        skeleton = np.zeros((p, p), dtype=int)

        symmetric = []
        asymmetric = []
        for i in range(p):
            for j in pc_results[i]:
                edge = (min(i, j), max(i, j))
                if i in pc_results[j]:
                    if edge not in symmetric:
                        symmetric.append(edge)
                else:
                    if edge not in asymmetric:
                        asymmetric.append(edge)

        for (i, j) in symmetric:
            skeleton[i, j] = 1
            skeleton[j, i] = 1

        # asymmetric edge: keep it if one direction fits clearly better (ANM)
        for (i, j) in asymmetric:
            stat_ij = self.anm_statistic(i, j)
            stat_ji = self.anm_statistic(j, i)
            if max(stat_ij, stat_ji) > min(stat_ij, stat_ji) * TAU:
                skeleton[i, j] = 1
                skeleton[j, i] = 1

        return skeleton

    # ------------------------------------------------------------------
    # Phase 3: orient every edge with ANM
    # ------------------------------------------------------------------

    def orient(self, skeleton):
        p = self.n_vars
        direction = np.zeros((p, p), dtype=int)
        for i in range(p):
            for j in range(i + 1, p):
                if skeleton[i, j] == 1:
                    score_ij = self.anm_statistic(i, j)
                    score_ji = self.anm_statistic(j, i)
                    if score_ij <= score_ji:
                        direction[i, j] = 1
                    else:
                        direction[j, i] = 1
        return direction

    # ------------------------------------------------------------------

    def run(self):
        """All three phases -> direction matrix (B_est[i, j] = 1 means i -> j)."""
        pc_results = {}
        for target in range(self.n_vars):
            pc, _ = self.learn_pc(target)
            pc_results[target] = pc

        skeleton = self.merge_skeleton(pc_results)
        return self.orient(skeleton)
