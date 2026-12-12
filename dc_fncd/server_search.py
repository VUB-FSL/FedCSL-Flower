"""dc_fncd/server_search.py - DC-FNCD server logic (no Flower).

The server has no data. It runs the search of DC-FNCD and, every time it needs
statistics, asks the clients. The replies of one request are SORTED BY CLIENT INDEX
(0, 1, ..., K-1): Guo adds the clients up in that order, and a different order can
change the last digits of a p-value.

Follows Guo's IntegratedFederatedCausalDiscovery + PrivacyPreservingServer
(Code_DC_FNCD/dc_fncd_speed.py) step by step:
  phase 1: PC set of every variable (marginal tests, then conditioning sets up to max_k)
  phase 2: symmetric edges kept; an asymmetric edge is kept if max/min ANM statistic > 2
  phase 3: every edge oriented by ANM (smaller statistic = causal direction)

Three modes for phase 1 (run-config key dc-batch):
  "none"     : plain port, one request (= one Flower round) per CI test, targets one after
               the other, like Guo's code.
  "parallel-c1" : (variant C1) the per-variable searches run side by side (paper,
               Proposition 3.12: they are "embarrassingly parallel"). Each round carries the
               next CI test of every target that is still searching. Within one target the
               tests, their order and the break rules are the same as in the plain mode
               (same code: learn_pc_steps).
  "parallel-c2" : (variant C2) as "parallel-c1", but a marginal test (empty Z) is always
               computed with X = larger index, Y = smaller index, which is the direction the
               plain search (and Guo's code) uses. Reason: Guo's cache treats X-Y and Y-X as
               one test, but the test is not symmetric (different frequencies for X and Y,
               only Y permuted); in "parallel-c1" most marginal tests are asked the other way
               round first, which changes their p-values.
Phases 2 and 3 (run-config key dc-anm-batch, works with every dc-batch mode):
  false : one request (round) per ANM statistic, like Guo's code.
  true  : (variant B) all ANM statistics of phase 2 in ONE round, then all ANM statistics
          of phase 3 in ONE round. Gives exactly the same numbers: an ANM statistic depends
          only on its two columns (KNN fit, no shuffling, no cache), not on the order.
Extras (each its own run-config key, measured one by one):
  dc-marginal-cap N (variant A, 0 = off): before phase 1, all marginal tests (empty Z) of
          all variables are sent in rounds of at most N tests, in the direction the plain
          search uses (X = larger index). Phase 1 then finds them in the cache. With
          dc-batch "none" this gives exactly the plain results (same tests, same direction,
          marginal tests use no residuals); with the parallel modes small differences
          against C2 are possible (the conditional tests of the variables start in a
          different order).
  dc-anm-one-round (variant B', needs dc-anm-batch = true): the ANM statistics of phase 2
          AND phase 3 in ONE round: both directions of every edge found in phase 1. Same
          numbers (an ANM statistic does not depend on the order).
CI tests found in the server cache need no request.
"""

from itertools import combinations

import numpy as np

TAU = 2  # phase 2: keep an asymmetric edge if max/min ANM statistic > TAU (hard-coded in Guo's code)


class DCFNCDSearch:

    def __init__(self, ask_clients, n_vars, alpha, max_k, n_permutations,
                 ask_clients_many=None, batch_mode="none", anm_batch=False,
                 marginal_cap=0, anm_one_round=False):
        """ask_clients(request) -> sorted replies for ONE request (one round).
        ask_clients_many(requests) -> one list of sorted replies per request, all in ONE round 
        (needed for the batch modes "parallel-c1" / "parallel-c2" and for anm_batch=True
        and for marginal_cap > 0)."""
        self.ask_clients = ask_clients
        self.ask_clients_many = ask_clients_many
        if batch_mode not in ("none", "parallel-c1", "parallel-c2"):
            raise ValueError(f"batch_mode must be none, parallel-c1 or parallel-c2, got '{batch_mode}'")
        self.batch_mode = batch_mode
        self.anm_batch = anm_batch
        if marginal_cap < 0:
            raise ValueError(f"marginal_cap must be 0 (off) or a positive number, got {marginal_cap}")
        if anm_one_round and not anm_batch:
            raise ValueError("anm_one_round needs anm_batch = True")
        self.marginal_cap = marginal_cap
        self.anm_one_round = anm_one_round
        self.n_vars = n_vars
        self.alpha = alpha
        self.max_k = max_k
        self.n_permutations = n_permutations

        self.ci_cache = {}      # (min(X,Y), max(X,Y), sorted Z) -> (p-value, statistic, independent)
        self.n_ci_tests = 0     # counted like Guo: cached tests included
        self.n_requests = 0     # rounds actually sent (phase 1 + phases 2 and 3)
        self.n_requests_phase1 = 0  # rounds before phase 2 (variant A rounds + phase 1)
        self.n_asymmetric = 0   # asymmetric edges checked in phase 2 (for the round count of variant B)
        self.n_skeleton_edges = 0   # edges after phase 2 (for the round count of variant B)

    # ------------------------------------------------------------------
    # Statistics from the client replies
    # ------------------------------------------------------------------

    def _ask(self, request):
        self.n_requests += 1
        return self.ask_clients(request)

    @staticmethod
    def _ci_key(var_x, var_y, var_z):
        """Guo's cache key: (X, Y, Z) and (Y, X, Z) are the same entry."""
        return (min(var_x, var_y), max(var_x, var_y), tuple(sorted(var_z)))

    def _ci_result(self, replies):
        """CI test result (p-value, statistic, independent) from the sorted client replies."""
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

        return (p_value, statistic, p_value > self.alpha)

    def ci_test(self, var_x, var_y, var_z):
        """Federated CI test of X and Y given Z -> (p-value, statistic, independent).
        One request (round) unless the test is in the cache."""
        key = self._ci_key(var_x, var_y, var_z)
        if key in self.ci_cache:
            return self.ci_cache[key]
        replies = self._ask({"type": "ci", "x": var_x, "y": var_y, "z": list(var_z)})
        result = self._ci_result(replies)
        self.ci_cache[key] = result
        return result

    def anm_statistic(self, cause, effect):
        """Federated ANM statistic of cause -> effect (smaller = more likely causal). One round."""
        replies = self._ask({"type": "anm", "cause": cause, "effect": effect})
        return self._anm_result(replies)

    def anm_statistics_one_round(self, pairs):
        """Variant B: ANM statistics of all (cause, effect) pairs in ONE round -> {pair: statistic}.
        No pairs -> no round."""
        stats = {}
        if not pairs:
            return stats
        requests = []
        for (cause, effect) in pairs:
            requests.append({"type": "anm", "cause": cause, "effect": effect})
        self.n_requests += 1
        all_replies = self.ask_clients_many(requests)
        for i in range(len(pairs)):
            stats[pairs[i]] = self._anm_result(all_replies[i])
        return stats

    def _anm_result(self, replies):
        """ANM statistic from the sorted client replies (same formula as Guo)."""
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

    def learn_pc_steps(self, target):
        """PC set of `target` (Guo's _learn_pc, same order and same break rules), step by step.

        This is a generator: every time a CI test is needed, it stops at `yield` and hands
        out the test (X, target, Z). Whoever runs it sends back the test result with
        .send(result) and the search continues. At the end it returns (pc, sepset).
        Plain mode answers each test at once; parallel mode collects the tests of all
        targets and answers them together in one round.
        """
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
            p_value, stat, independent = yield (i, target, [])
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
                        p_value, stat, independent = yield (X, target, Z)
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

    def learn_pc(self, target):
        """Plain mode: run learn_pc_steps and answer every test at once (one round each)."""
        steps = self.learn_pc_steps(target)
        try:
            test = next(steps)                      # first test
            while True:
                var_x, var_y, var_z = test
                result = self.ci_test(var_x, var_y, var_z)
                test = steps.send(result)           # answer it, get the next test
        except StopIteration as finished:
            return finished.value                   # (pc, sepset)

    def phase1_parallel(self):
        """Parallel mode: all targets search side by side.

        Each round: every target that is still searching gets its next test. Tests already
        in the cache are answered at once (no round). The remaining tests go to the clients
        together in ONE round; if two targets need the same cached entry in the same round
        (e.g. X-Y and Y-X), it is asked once, in the direction of the lower target index
        (the target that asks it first in the plain order). In "parallel-c2" a marginal 
        test (empty Z) is always asked as X = larger index, Y = smaller index.
        Returns {target: pc}.
        """
        steps = {}
        next_test = {}      # target -> test it is waiting for
        pc_results = {}

        # start every search: get its first test
        for target in range(self.n_vars):
            steps[target] = self.learn_pc_steps(target)
            try:
                next_test[target] = next(steps[target])
            except StopIteration as finished:
                pc_results[target] = finished.value[0]

        while next_test:
            # 1. answer tests that are already in the cache, collect the others for this round
            requests = []           # tests sent to the clients this round
            request_keys = []       # their cache keys, same order
            for target in sorted(next_test.keys()):
                while target in next_test:
                    var_x, var_y, var_z = next_test[target]
                    key = self._ci_key(var_x, var_y, var_z)
                    if key in self.ci_cache:
                        try:
                            next_test[target] = steps[target].send(self.ci_cache[key])
                        except StopIteration as finished:
                            pc_results[target] = finished.value[0]
                            del next_test[target]
                    else:
                        if key not in request_keys:
                            if not var_z and self.batch_mode == "parallel-c2":
                                # marginal test in the direction the plain search computes it
                                var_x, var_y = max(var_x, var_y), min(var_x, var_y)
                            requests.append({"type": "ci", "x": var_x, "y": var_y, "z": list(var_z)})
                            request_keys.append(key)
                        break       # this target waits for this round's answer

            if not requests:
                break               # every search is finished

            # 2. one round for all collected tests
            self.n_requests += 1
            all_replies = self.ask_clients_many(requests)
            for i in range(len(requests)):
                self.ci_cache[request_keys[i]] = self._ci_result(all_replies[i])

            # 3. give every waiting target its answer and get its next test
            for target in sorted(next_test.keys()):
                var_x, var_y, var_z = next_test[target]
                key = self._ci_key(var_x, var_y, var_z)
                try:
                    next_test[target] = steps[target].send(self.ci_cache[key])
                except StopIteration as finished:
                    pc_results[target] = finished.value[0]
                    del next_test[target]

        return pc_results

    def marginal_tests_first(self):
        """Variant A: all marginal tests (empty Z) of all variables before phase 1, at most
        marginal_cap tests per round. Each pair once, as X = larger index, Y = smaller index
        (the direction the plain search computes it). Results go into the CI cache only;
        the CI-test counter is not changed (phase 1 counts the tests when it uses them)."""
        requests = []
        keys = []
        for i in range(self.n_vars):
            for j in range(i + 1, self.n_vars):
                requests.append({"type": "ci", "x": j, "y": i, "z": []})
                keys.append(self._ci_key(j, i, []))
        for start in range(0, len(requests), self.marginal_cap):
            end = min(start + self.marginal_cap, len(requests))
            self.n_requests += 1
            all_replies = self.ask_clients_many(requests[start:end])
            for t in range(end - start):
                self.ci_cache[keys[start + t]] = self._ci_result(all_replies[t])

    # ------------------------------------------------------------------
    # Phase 2: merge the PC sets into a skeleton
    # ------------------------------------------------------------------

    def merge_skeleton(self, pc_results, stats=None):
        """stats: ANM statistics already computed (variant B'), else asked here."""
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
        self.n_asymmetric = len(asymmetric)

        # variant B: all ANM statistics of this phase in one round
        if self.anm_batch and stats is None:
            pairs = []
            for (i, j) in asymmetric:
                pairs.append((i, j))
                pairs.append((j, i))
            stats = self.anm_statistics_one_round(pairs)

        # asymmetric edge: keep it if one direction fits clearly better (ANM)
        for (i, j) in asymmetric:
            if self.anm_batch:
                stat_ij = stats[(i, j)]
                stat_ji = stats[(j, i)]
            else:
                stat_ij = self.anm_statistic(i, j)
                stat_ji = self.anm_statistic(j, i)
            if max(stat_ij, stat_ji) > min(stat_ij, stat_ji) * TAU:
                skeleton[i, j] = 1
                skeleton[j, i] = 1

        return skeleton

    # ------------------------------------------------------------------
    # Phase 3: orient every edge with ANM
    # ------------------------------------------------------------------

    def orient(self, skeleton, stats=None):
        """stats: ANM statistics already computed (variant B'), else asked here."""
        p = self.n_vars
        direction = np.zeros((p, p), dtype=int)
        self.n_skeleton_edges = int(skeleton.sum() // 2)

        # variant B: all ANM statistics of this phase in one round
        if self.anm_batch and stats is None:
            pairs = []
            for i in range(p):
                for j in range(i + 1, p):
                    if skeleton[i, j] == 1:
                        pairs.append((i, j))
                        pairs.append((j, i))
            stats = self.anm_statistics_one_round(pairs)

        for i in range(p):
            for j in range(i + 1, p):
                if skeleton[i, j] == 1:
                    if self.anm_batch:
                        score_ij = stats[(i, j)]
                        score_ji = stats[(j, i)]
                    else:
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
        if self.marginal_cap > 0:
            self.marginal_tests_first()                 # variant A
        if self.batch_mode in ("parallel-c1", "parallel-c2"):
            pc_results = self.phase1_parallel()
        else:
            pc_results = {}
            for target in range(self.n_vars):
                pc, _ = self.learn_pc(target)
                pc_results[target] = pc
        self.n_requests_phase1 = self.n_requests

        stats = None
        if self.anm_one_round:
            # variant B': both directions of every edge found in phase 1, in one round.
            # Phase 2 needs the asymmetric edges, phase 3 the kept ones (all among these).
            pairs = []
            for i in range(self.n_vars):
                for j in range(i + 1, self.n_vars):
                    if j in pc_results[i] or i in pc_results[j]:
                        pairs.append((i, j))
                        pairs.append((j, i))
            stats = self.anm_statistics_one_round(pairs)

        skeleton = self.merge_skeleton(pc_results, stats)
        return self.orient(skeleton, stats)

    def rounds_with_b(self):
        """Rounds this run needs with variant B (phases 2 and 3 in one round each), also when
        it ran without B: phase-1 rounds + 1 + 1 (a phase without requests needs no round)."""
        rounds = self.n_requests_phase1
        if self.n_asymmetric > 0:
            rounds += 1
        if self.n_skeleton_edges > 0:
            rounds += 1
        return rounds
