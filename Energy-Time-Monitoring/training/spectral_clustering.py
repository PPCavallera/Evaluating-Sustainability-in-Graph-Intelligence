import numpy as np
import scipy as sp
from sklearn.cluster import AgglomerativeClustering


def _dinv(D):
    '''
    Computes inverse of diagonal matrix.
    '''
    eps = 1e-8
    d = np.diag(D)
    if np.any(d < eps):
        print('Warning: Ill-conditioned or singular matrix.')
    return np.diag(1 / d)


def _sortEig(A, evs=5, which='LM'):
    '''
    Computes eigenvalues and eigenvectors of A and sorts them in decreasing lexicographic order.

    :param evs: number of eigenvalues/eigenvectors
    :return:    sorted eigenvalues and eigenvectors
    '''
    n = A.shape[0]
    if evs < n:
        d, V = sp.sparse.linalg.eigs(A, evs, which=which)
    else:
        d, V = sp.linalg.eig(A)
    ind = d.argsort()[::-1]  # [::-1] reverses the list of indices
    return (d[ind], V[:, ind])


def _transitionMatrix(A, variant='rw'):
    '''
    Compute transition probability matrix.

    :param variant: Choose 'rw' (random-walk),
                            'fb' (forward-backward).
    '''
    D = np.diag(np.sum(A, 1))
    P = _dinv(D) @ A

    if variant == 'rw':
        return P
    elif variant == 'fb':
        D_nu = np.diag(np.sum(P, 0))  # uniform density mapped forward
        Q = P @ _dinv(D_nu) @ P.T
        return Q
    else:
        print('Unknown type.')


def spectralClustering(A, nc, variant='rw', mode=0):
    P = _transitionMatrix(A, variant)
    d, V = _sortEig(P, evs=nc, which='LR')

    kmeans = AgglomerativeClustering(n_clusters=nc).fit(np.real(V))
    c = kmeans.labels_
    return (d, V, c)
