"""Sparse cotangent Laplacian and mass matrix."""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy import sparse


def _cot(u: np.ndarray, v: np.ndarray) -> float:
    cross = u[0] * v[1] - u[1] * v[0] if u.shape[0] == 2 else np.linalg.norm(np.cross(u, v))
    if u.shape[0] == 3:
        cross = float(np.linalg.norm(np.cross(u, v)))
        dot = float(np.dot(u, v))
    else:
        cross = float(abs(cross))
        dot = float(np.dot(u, v))
    if cross < 1e-12:
        return 0.0
    return dot / cross


def cotangent_laplacian(vertices: np.ndarray, faces: np.ndarray) -> sparse.csr_matrix:
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    n = len(v)
    rows = []
    cols = []
    data = []
    for tri in f:
        i, j, k = int(tri[0]), int(tri[1]), int(tri[2])
        pi, pj, pk = v[i], v[j], v[k]
        cot_i = _cot(pj - pi, pk - pi)
        cot_j = _cot(pk - pj, pi - pj)
        cot_k = _cot(pi - pk, pj - pk)
        for a, b, cot in ((j, k, cot_i), (k, i, cot_j), (i, j, cot_k)):
            w = 0.5 * cot
            rows.extend([a, b, a, b])
            cols.extend([b, a, a, b])
            data.extend([-w, -w, w, w])
    L = sparse.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
    # Numerical cleanup: isolated vertices get a tiny diagonal so solves stay defined.
    diag = np.asarray(L.diagonal())
    missing = np.flatnonzero(np.abs(diag) < 1e-12)
    if len(missing):
        L = L + sparse.csr_matrix((np.full(len(missing), 1e-8), (missing, missing)), shape=(n, n))
    return L


def vertex_mass(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    v = np.asarray(vertices, dtype=np.float64)
    mass = np.zeros(len(v), dtype=np.float64)
    for tri in np.asarray(faces, dtype=np.int32):
        p0, p1, p2 = v[tri[0]], v[tri[1]], v[tri[2]]
        area = 0.5 * float(np.linalg.norm(np.cross(p1 - p0, p2 - p0)))
        mass[tri] += area / 3.0
    mass[mass < 1e-12] = 1e-12
    return mass


def uniform_laplacian(faces: np.ndarray, n: int) -> sparse.csr_matrix:
    rows = []
    cols = []
    data = []
    neigh = [set() for _ in range(n)]
    for tri in np.asarray(faces, dtype=np.int32):
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        neigh[a].update((b, c))
        neigh[b].update((a, c))
        neigh[c].update((a, b))
    for i, ns in enumerate(neigh):
        if not ns:
            rows.append(i)
            cols.append(i)
            data.append(1.0)
            continue
        w = 1.0 / len(ns)
        rows.append(i)
        cols.append(i)
        data.append(1.0)
        for j in ns:
            rows.append(i)
            cols.append(j)
            data.append(-w)
    return sparse.coo_matrix((data, (rows, cols)), shape=(n, n)).tocsr()
