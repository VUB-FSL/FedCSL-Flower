"""Tests for DC-FNCD (dc_fncd/), without Flower.

The clients are simulated in this process with dc_fncd/client_stats.py (the same maths
as the Flower clients). Small data and small settings (L 20, B 20), so the tests take
seconds. Data: a tiny nonlinear dataset made here (5 variables, 3 clients), so the tests
do not need Guo's example data or a data generator run.

What is tested:
1. plain mode finds the true skeleton of the tiny dataset
2. variant B (dc-anm-batch), B' (dc-anm-one-round) and A (dc-marginal-cap) never change
   the result of plain mode (same graph, same number of CI tests), only the rounds
3. the batch modes (parallel-c1 / parallel-c2, with B, B' and A) give the same graph as
   plain on this dataset, with fewer rounds; C2 also needs the same number of CI tests as
   plain here. Note: for C1/C2
   this is not guaranteed in general (see server_search.py), so this checks that nothing
   changed on this data.
4. plain, C2 and A send every marginal test as X = larger index (Guo's direction), C1 not
5. wrong settings are rejected

Run: python -m pytest tests/test_dc_fncd.py -v -s
"""
import numpy as np
import pytest

from dc_fncd.client_stats import anm_statistics, ci_statistics, make_client_state
from dc_fncd.server_search import DCFNCDSearch

L = 20              # frequencies (small, for speed)
B = 20              # permutations (small, for speed)
K_NN = 5
ALPHA = 0.05
MAX_K = 3
SEED = 123


def make_data():
    """Tiny nonlinear dataset, 3 clients x 200 rows: a -> b -> c -> e <- d.
    The columns are stored in a mixed order, so that some true arrows go from a higher to
    a lower column index (otherwise a bug that always orients "lower -> higher" would
    still give the true graph)."""
    rng = np.random.RandomState(7)
    n = 600
    a = rng.uniform(-2, 2, n)
    b = np.sin(1.5 * a) + 0.3 * rng.randn(n)
    c = b ** 2 + 0.3 * rng.randn(n)
    d = rng.uniform(-2, 2, n)
    e = np.tanh(c) + 0.8 * np.cos(d) + 0.3 * rng.randn(n)
    # column order: 0 = c, 1 = a, 2 = e, 3 = b, 4 = d
    data = np.column_stack([c, a, e, b, d])
    clients = [data[0:200], data[200:400], data[400:600]]
    B_true = np.zeros((5, 5), dtype=int)
    # a -> b = 1 -> 3, b -> c = 3 -> 0, c -> e = 0 -> 2, d -> e = 4 -> 2
    for (i, j) in [(1, 3), (3, 0), (0, 2), (4, 2)]:
        B_true[i, j] = 1
    return clients, B_true


def run_search(clients, **settings):
    """One DC-FNCD run with simulated clients (client index order 0..K-1).
    Returns the search object (counters) and the learned direction matrix."""
    states = []
    for k in range(len(clients)):
        states.append(make_client_state(clients[k], L, K_NN, SEED))

    def ask_clients(request):
        replies = []
        for k in range(len(states)):
            if request["type"] == "ci":
                replies.append(ci_statistics(states[k], request["x"], request["y"], request["z"],
                                             B, SEED + k))
            else:
                replies.append(anm_statistics(states[k], request["cause"], request["effect"]))
        return replies

    def ask_clients_many(requests):
        all_replies = []
        for request in requests:
            all_replies.append(ask_clients(request))
        return all_replies

    search = DCFNCDSearch(ask_clients, clients[0].shape[1], ALPHA, MAX_K, B,
                          ask_clients_many=ask_clients_many, **settings)
    B_est = search.run()
    return search, B_est


def skeleton(B_dir):
    return ((B_dir + B_dir.T) > 0).astype(int)


@pytest.fixture(scope="module")
def data():
    return make_data()


@pytest.fixture(scope="module")
def plain(data):
    clients, _ = data
    return run_search(clients, batch_mode="none")


def test_plain_finds_true_skeleton(data, plain):
    _, B_true = data
    search, B_est = plain
    print(f"\nplain: {search.n_ci_tests} CI tests, {search.n_requests} rounds")
    print("true edges   :", [tuple(e) for e in np.argwhere(B_true == 1).tolist()])
    print("learned edges:", [tuple(e) for e in np.argwhere(B_est == 1).tolist()])
    assert np.array_equal(skeleton(B_est), skeleton(B_true))


@pytest.mark.parametrize("settings", [
    {"anm_batch": True},
    {"anm_batch": True, "anm_one_round": True},
    {"marginal_cap": 4},
    {"marginal_cap": 4, "anm_batch": True, "anm_one_round": True},
])
def test_extras_never_change_plain(data, plain, settings):
    """B, B' and A only group requests; in plain mode the result must stay exactly the same."""
    clients, _ = data
    plain_search, plain_B = plain
    search, B_est = run_search(clients, batch_mode="none", **settings)
    print(f"\nplain + {settings}: {search.n_ci_tests} CI tests, {search.n_requests} rounds "
          f"(plain: {plain_search.n_ci_tests}, {plain_search.n_requests})")
    assert np.array_equal(B_est, plain_B)
    assert search.n_ci_tests == plain_search.n_ci_tests
    assert search.n_requests < plain_search.n_requests


@pytest.mark.parametrize("settings", [
    {"batch_mode": "parallel-c1"},
    {"batch_mode": "parallel-c2"},
    {"batch_mode": "parallel-c2", "anm_batch": True},
    {"batch_mode": "parallel-c2", "anm_batch": True, "anm_one_round": True, "marginal_cap": 4},
])
def test_batch_modes_same_graph_fewer_rounds(data, plain, settings):
    clients, _ = data
    plain_search, plain_B = plain
    search, B_est = run_search(clients, **settings)
    print(f"\n{settings}: {search.n_ci_tests} CI tests, {search.n_requests} rounds "
          f"(plain: {plain_search.n_ci_tests}, {plain_search.n_requests})")
    assert np.array_equal(B_est, plain_B)
    assert search.n_requests < plain_search.n_requests
    if settings["batch_mode"] == "parallel-c2":
        assert search.n_ci_tests == plain_search.n_ci_tests


def marginal_directions(clients, batch_mode, marginal_cap=0):
    """(X, Y) of every marginal test (empty Z) actually sent to the clients."""
    sent = []
    states = []
    for k in range(len(clients)):
        states.append(make_client_state(clients[k], L, K_NN, SEED))

    def ask_clients(request):
        if request["type"] == "ci" and not request["z"]:
            sent.append((request["x"], request["y"]))
        replies = []
        for k in range(len(states)):
            if request["type"] == "ci":
                replies.append(ci_statistics(states[k], request["x"], request["y"], request["z"],
                                             B, SEED + k))
            else:
                replies.append(anm_statistics(states[k], request["cause"], request["effect"]))
        return replies

    def ask_clients_many(requests):
        all_replies = []
        for request in requests:
            all_replies.append(ask_clients(request))
        return all_replies

    search = DCFNCDSearch(ask_clients, clients[0].shape[1], ALPHA, MAX_K, B,
                          ask_clients_many=ask_clients_many, batch_mode=batch_mode,
                          marginal_cap=marginal_cap)
    search.run()
    return sent


def test_marginal_test_direction(data):
    """Plain, C2 and A send every marginal test as X = larger index, Y = smaller index
    (the direction of Guo's code); C1 sends some the other way round."""
    clients, _ = data
    plain_sent = marginal_directions(clients, "none")
    c1_sent = marginal_directions(clients, "parallel-c1")
    c2_sent = marginal_directions(clients, "parallel-c2")
    c1_reversed = [t for t in c1_sent if t[0] < t[1]]
    print(f"\nmarginal tests sent: plain {len(plain_sent)}, C1 {len(c1_sent)} "
          f"({len(c1_reversed)} with X < Y), C2 {len(c2_sent)}")
    assert all(x > y for (x, y) in plain_sent)
    assert all(x > y for (x, y) in c2_sent)
    assert len(c1_reversed) > 0
    for mode in ["none", "parallel-c2"]:
        a_sent = marginal_directions(clients, mode, marginal_cap=4)
        assert len(a_sent) == 10                    # every pair of the 5 variables once
        assert all(x > y for (x, y) in a_sent)


def test_a_round_count(data, plain):
    """Plain + A: the 10 marginal rounds of plain become ceil(10 / cap) rounds, the rest stays."""
    clients, _ = data
    plain_search, _ = plain
    for cap in [3, 4, 10, 50]:
        search, _ = run_search(clients, batch_mode="none", marginal_cap=cap)
        expected = plain_search.n_requests - 10 + (10 + cap - 1) // cap
        print(f"\ncap {cap}: rounds {search.n_requests}, expected {expected}")
        assert search.n_requests == expected


def test_rounds_with_b_matches_real_b(data):
    """rounds_with_b() (computed in a run without B) = rounds of the same run with B."""
    clients, _ = data
    search_no_b, _ = run_search(clients, batch_mode="parallel-c2")
    search_b, _ = run_search(clients, batch_mode="parallel-c2", anm_batch=True)
    print(f"\ncomputed {search_no_b.rounds_with_b()}, real {search_b.n_requests}")
    assert search_no_b.rounds_with_b() == search_b.n_requests


@pytest.mark.parametrize("settings", [
    {"batch_mode": "parallel"},                      # old name, no longer valid
    {"batch_mode": "none", "anm_one_round": True},   # B' needs B
    {"batch_mode": "none", "marginal_cap": -1},
])
def test_wrong_settings_rejected(settings):
    with pytest.raises(ValueError):
        DCFNCDSearch(None, 5, ALPHA, MAX_K, B, **settings)
