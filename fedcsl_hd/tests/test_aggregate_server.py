"""Tests for the server-side weighted votes (fedcsl_hd/aggregate_server.py).

Run (from the repo folder):
    python -m pytest fedcsl_hd/tests/test_aggregate_server.py -v
"""
import numpy as np

from fedcsl_hd.aggregate_server import client_weight, merge_skeletons, weighted_vote


def test_client_weight_is_log_of_sample_size():
    assert np.isclose(client_weight(3000), np.log(3000))


def test_vote_example():
    # 3 variables A, B, C; 3 clients with weights 8.0, 8.7, 9.1
    #   A-B: clients 1 and 2 have it, client 3 not  -> 8.0 + 8.7 - 9.1 =  7.6 (kept)
    #   A-C: only client 1 has it                   -> 8.0 - 8.7 - 9.1 = -9.8 (dropped)
    #   B-C: nobody has it                          -> -25.8                  (dropped)
    def skel(edges):
        S = np.zeros((3, 3), dtype=int)
        for i, j in edges:
            S[i, j] = S[j, i] = 1
        return S

    skeletons = [skel([(0, 1), (0, 2)]), skel([(0, 1)]), skel([])]
    weights = [8.0, 8.7, 9.1]

    total = weighted_vote(skeletons, weights)
    assert np.isclose(total[0, 1], 7.6)
    assert np.isclose(total[0, 2], -9.8)
    assert np.isclose(total[1, 2], -25.8)
    assert (np.diag(total) == 0).all(), "diagonal must be 0"

    merged = merge_skeletons(skeletons, weights)
    assert merged[0, 1] and merged[1, 0], "A-B must be kept (both directions)"
    assert not merged[0, 2] and not merged[1, 2], "A-C and B-C must be dropped"


def test_tie_is_dropped():
    # Two clients with the same weight disagree: total 0, which is not > 0 -> dropped
    a = np.array([[0, 1], [1, 0]])
    b = np.zeros((2, 2), dtype=int)
    assert not merge_skeletons([a, b], [5.0, 5.0])[0, 1]


def test_all_clients_agree():
    S = np.array([[0, 1, 0], [1, 0, 1], [0, 1, 0]])
    merged = merge_skeletons([S, S, S], [7.0, 8.0, 9.0])
    assert (merged == (S == 1)).all(), "if every client has the same skeleton, the merge must equal it"
