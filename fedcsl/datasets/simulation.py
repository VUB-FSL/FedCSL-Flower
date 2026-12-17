import logging
import random

import networkx as nx
import numpy as np
from scipy.special import expit as sigmoid

# Library module: never call logging.basicConfig here — it would hijack the
# root logger of every process that imports this (Flower, Ray workers, tests).
logger = logging.getLogger(__name__)

# This code defines the main data loading function `load_partition` which generates local data for a given client based on the run configuration.
# It supports both benchmark datasets (sachs/child/alarm) and simulated data with IID or Non-IID heterogeneity.
# The function returns the local data for the client.

# Most of this code is from the original code in `fedag/datasets/partition.py` 
# to include support for benchmark datasets and to implement a more flexible way of generating Non-IID data using 
# either a Dirichlet distribution or uniform random sampling.


def set_random_seed(seed):
    """Seed the GLOBAL numpy/random RNGs.

    Deliberately kept (instead of np.random.default_rng Generators) so the
    generated datasets stay bit-identical to the reference gCastle / FedDAG
    implementation the paper results are based on. Every entry point that
    generates data re-seeds explicitly, so results do not depend on call order.
    """
    random.seed(seed)
    np.random.seed(seed)


class DAG(object):
    
    @staticmethod
    def _random_permutation(M):
        # np.random.permutation permutes first axis only
        P = np.random.permutation(np.eye(M.shape[0]))
        # P is a permutation matrix, so P.T @ M @ P is a pure index permutation:
        # (P.T @ M @ P)[a, b] == M[perm[a], perm[b]] with perm = P.argmax(axis=0).
        # The astype keeps the dtype the dense matmul produced (promotion with float64).
        perm = P.argmax(axis=0)
        return M[perm][:, perm].astype(np.result_type(M.dtype, P.dtype), copy=False)

    @staticmethod
    def _random_acyclic_orientation(B_und):
        B = np.tril(DAG._random_permutation(B_und), k=-1)
        B_perm = DAG._random_permutation(B)
        return B_perm

    @staticmethod
    def _graph_to_adjmat(G):
        return nx.to_numpy_array(G)

    @staticmethod
    def _BtoW_2(B, d, w_range, num):
        U = np.random.uniform(low=w_range[0], high=w_range[1], size=[num, d, d])
        U[np.random.rand(num, d, d) < 0.5] *= -1
        W = (B != 0).astype(float) * U
        return W

    @staticmethod
    def er_graph(n_nodes, n_edges, weight_range=None, seed=None, num_client=10):

        assert n_nodes > 0
        set_random_seed(seed)
        # Erdos-Renyi
        creation_prob = (2 * n_edges) / (n_nodes ** 2)
        G_und = nx.erdos_renyi_graph(n=n_nodes, p=creation_prob, seed=seed)
        B_und = DAG._graph_to_adjmat(G_und)
        B = DAG._random_acyclic_orientation(B_und)
        if weight_range is None:
            return B
        else:
            W_2 = DAG._BtoW_2(B, n_nodes, weight_range, num_client)
        return B, W_2

class IIDSimulation(object):
    '''
    Simulate IID datasets for causal structure learning.

    Parameters
    ----------
    W: np.ndarray
        Weighted adjacency matrix for the target causal graph.
    n: int
        Number of samples for standard trainning dataset.
    method: str, (linear or nonlinear), default='linear'
        Distribution for standard trainning dataset.
    sem_type: str
        Only used when method='nonlinear': mlp, mim, gp, gp-add, quadratic.
        (Linear SEMs always use gaussian noise.)
    noise_scale: float
        Scale parameter of noise distribution in linear SEM.
    '''
    def __init__(self, W, n=1000, method='linear', 
                 sem_type='gp', noise_scale=1.0, seed=2022):

        self.B = (W != 0).astype(int)
        set_random_seed(seed)
        if method == 'linear':
            self.X = IIDSimulation._simulate_linear_sem(
                    W, n, noise_scale=noise_scale)
        elif method == 'nonlinear':
            self.X = IIDSimulation._simulate_nonlinear_sem(
                    W, n, sem_type, noise_scale)
        logger.info('Finished synthetic dataset')

    @staticmethod
    def _simulate_linear_sem(W, n, noise_scale):
        """
        Simulate samples from a linear SEM with gaussian noise:
        x_j = X_pa @ W[pa, j] + z_j,  z_j ~ N(0, scale_j).

        Parameters
        ----------
        W: np.ndarray
            [d, d] weighted adj matrix of DAG.
        n: int
            Number of samples.
        noise_scale: float
            Scale parameter of the gaussian noise.

        Return
        ------
        X: np.ndarray
            [n, d] sample matrix
        """
        d = W.shape[0]
        if noise_scale is None:
            scale_vec = np.ones(d)
        elif np.isscalar(noise_scale):
            scale_vec = noise_scale * np.ones(d)
        else:
            if len(noise_scale) != d:
                raise ValueError('noise scale must be a scalar or has length d')
            scale_vec = noise_scale
        G_nx =  nx.from_numpy_array(W, create_using=nx.DiGraph)
        if not nx.is_directed_acyclic_graph(G_nx):
            raise ValueError('W must be a DAG')
        ordered_vertices = list(nx.topological_sort(G_nx))
        assert len(ordered_vertices) == d
        X = np.zeros([n, d])
        for j in ordered_vertices:
            parents = list(G_nx.predecessors(j))
            z = np.random.normal(scale=scale_vec[j], size=n)
            X[:, j] = X[:, parents] @ W[parents, j] + z
        return X

    @staticmethod
    def _simulate_nonlinear_sem(W, n, sem_type, noise_scale):
        """
        Simulate samples from nonlinear SEM.

        Parameters
        ----------
        B: np.ndarray
            [d, d] binary adj matrix of DAG.
        n: int
            Number of samples.
        sem_type: str
            mlp, mim, gp, gp-add, or quadratic.
        noise_scale: float
            Scale parameter of noise distribution in linear SEM.

        Return
        ------
        X: np.ndarray
            [n, d] sample matrix
        """
        if sem_type == 'quadratic':
            return IIDSimulation._simulate_quad_sem(W, n, noise_scale)

        def _simulate_single_equation(X, scale):
            """X: [n, num of parents], x: [n]"""
            z = np.random.normal(scale=scale, size=n)
            pa_size = X.shape[1]
            if pa_size == 0:
                return z
            if sem_type == 'mlp':
                hidden = 100
                W1 = np.random.uniform(low=0.5, high=2.0, size=[pa_size, hidden])
                W1[np.random.rand(*W1.shape) < 0.5] *= -1
                W2 = np.random.uniform(low=0.5, high=2.0, size=hidden)
                W2[np.random.rand(hidden) < 0.5] *= -1
                x = sigmoid(X @ W1) @ W2 + z
            elif sem_type == 'mim':
                w1 = np.random.uniform(low=0.5, high=2.0, size=pa_size)
                w1[np.random.rand(pa_size) < 0.5] *= -1
                w2 = np.random.uniform(low=0.5, high=2.0, size=pa_size)
                w2[np.random.rand(pa_size) < 0.5] *= -1
                w3 = np.random.uniform(low=0.5, high=2.0, size=pa_size)
                w3[np.random.rand(pa_size) < 0.5] *= -1
                x = np.tanh(X @ w1) + np.cos(X @ w2) + np.sin(X @ w3) + z
            elif sem_type == 'gp':
                from sklearn.gaussian_process import GaussianProcessRegressor
                gp = GaussianProcessRegressor()
                x = gp.sample_y(X, random_state=None).flatten() + z
            elif sem_type == 'gp-add':
                from sklearn.gaussian_process import GaussianProcessRegressor
                gp = GaussianProcessRegressor()
                x = sum([gp.sample_y(X[:, i, None], random_state=None).flatten()
                        for i in range(X.shape[1])]) + z
            else:
                raise ValueError('Unknown sem type. In a nonlinear model, \
                                 the options are as follows: mlp, mim, \
                                 gp, gp-add, or quadratic.')
            return x

        B = (W != 0).astype(int)
        d = B.shape[0]
        if noise_scale is None:
            scale_vec = np.ones(d)
        elif np.isscalar(noise_scale):
            scale_vec = noise_scale * np.ones(d)
        else:
            if len(noise_scale) != d:
                raise ValueError('noise scale must be a scalar or has length d')
            scale_vec = noise_scale

        X = np.zeros([n, d])
        G_nx =  nx.from_numpy_array(B, create_using=nx.DiGraph)
        ordered_vertices = list(nx.topological_sort(G_nx))
        assert len(ordered_vertices) == d
        for j in ordered_vertices:
            parents = list(G_nx.predecessors(j))
            X[:, j] = _simulate_single_equation(X[:, parents], scale_vec[j])
        return X

    @staticmethod
    def _simulate_quad_sem(W, n, noise_scale):
        """
        Simulate samples from a quadratic SEM.
        x_j = X_pa^2 @ W[pa, j] + z_j  (quadratic function of parent values).
        """
        B = (W != 0).astype(int)
        d = B.shape[0]
        if noise_scale is None:
            scale_vec = np.ones(d)
        elif np.isscalar(noise_scale):
            scale_vec = noise_scale * np.ones(d)
        else:
            if len(noise_scale) != d:
                raise ValueError('noise scale must be a scalar or has length d')
            scale_vec = noise_scale

        X = np.zeros([n, d])
        G_nx = nx.from_numpy_array(B, create_using=nx.DiGraph)
        ordered_vertices = list(nx.topological_sort(G_nx))
        assert len(ordered_vertices) == d
        for j in ordered_vertices:
            parents = list(G_nx.predecessors(j))
            z = np.random.normal(scale=scale_vec[j], size=n)
            if len(parents) == 0:
                X[:, j] = z
            else:
                X[:, j] = (X[:, parents] ** 2) @ W[parents, j] + z
        return X

def property_generation(num_client):
    """
        Simulate the random data property for each client.

        Parameters
        ----------
        num_client: Number of the clients

        Explainations
        ----------
        linearity: Decide if it is linear model.
        nonlinear_type: Decide the SEM type for each client.
        noise_scale: Decide the noise scale.
        Please refer to our experimental results section.

        Return
        ------
        X: np.ndarray
            [num_client, 3] sample matrix
        """

    linearity = np.random.randint(0, 2, (num_client, 1))
    nonlinear_type = np.random.randint(0, 4, (num_client, 1))
    noise_scale = np.random.randint(0, 2, (num_client, 1))

    return np.hstack([linearity, nonlinear_type, noise_scale])


def dirichlet_property_generation(num_client: int, dirichletAlpha: float, seed: int = 42) -> np.ndarray:
    """Generate Non-IID client properties controlled by a Dirichlet parameter.

    Same output layout as property_generation(): columns are
    [linearity, nonlinear_type, noise_scale_idx] where
    noise_scale_idx 0 → 0.8 and 1 → 1.0.

    The noise_scale column is sampled via Dirichlet so that:
      - low dirichletAlpha  (e.g. 0.1) → clients concentrate on one noise category → high heterogeneity
      - high dirichletAlpha (e.g. 10.0) → clients spread evenly across categories  → low heterogeneity

    linearity and nonlinear_type are still drawn uniformly (independent of alpha).
    """
    rng = np.random.default_rng(seed)
    linearity = rng.integers(0, 2, size=(num_client, 1))
    nonlinear_type = rng.integers(0, 4, size=(num_client, 1))
    concentration = np.full(2, dirichletAlpha)
    noise_scale = np.array([
        int(np.argmax(rng.dirichlet(concentration)))
        for _ in range(num_client)
    ]).reshape(num_client, 1)
    return np.hstack([linearity, nonlinear_type, noise_scale])

