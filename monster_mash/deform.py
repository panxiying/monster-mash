"""As-rigid-as-possible deformation with simple layered depth ordering."""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse.linalg import factorized

from scipy import sparse


class ArapSolver:
    def __init__(self, vertices: np.ndarray, faces: np.ndarray, part_ids: Optional[np.ndarray] = None):
        self.rest = np.asarray(vertices, dtype=np.float64).copy()
        self.faces = np.asarray(faces, dtype=np.int32)
        self.part_ids = None if part_ids is None else np.asarray(part_ids, dtype=np.int32)
        self.n = len(self.rest)
        self.neighbors = self._neighbors()
        self.L = self._uniform_laplacian().tocsc()
        self.current = self.rest.copy()

    def _uniform_laplacian(self) -> sparse.csr_matrix:
        rows = []
        cols = []
        data = []
        for i, neigh in enumerate(self.neighbors):
            rows.append(i)
            cols.append(i)
            data.append(float(len(neigh) if neigh else 1))
            for j in neigh:
                rows.append(i)
                cols.append(j)
                data.append(-1.0)
        return sparse.coo_matrix((data, (rows, cols)), shape=(self.n, self.n)).tocsr()

    def _neighbors(self) -> List[List[int]]:
        neigh = [set() for _ in range(self.n)]
        for tri in self.faces:
            a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
            neigh[a].update((b, c))
            neigh[b].update((a, c))
            neigh[c].update((a, b))
        return [sorted(s) for s in neigh]

    def _rotations(self, current: np.ndarray) -> List[np.ndarray]:
        rotations = []
        for i in range(self.n):
            cov = np.zeros((3, 3), dtype=np.float64)
            pi = self.rest[i]
            qi = current[i]
            for j in self.neighbors[i]:
                cov += np.outer(current[j] - qi, self.rest[j] - pi)
            if not self.neighbors[i]:
                rotations.append(np.eye(3))
                continue
            u, _, vt = np.linalg.svd(cov)
            r = u @ vt
            if np.linalg.det(r) < 0:
                u[:, -1] *= -1
                r = u @ vt
            rotations.append(r)
        return rotations

    def solve(
        self,
        handles: Dict[int, Sequence[float]],
        iterations: int = 4,
        initial: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        current = self.rest.copy() if initial is None else np.asarray(initial, dtype=np.float64).copy()
        handle_ids = np.asarray(sorted(handles), dtype=np.int32)
        free = np.setdiff1d(np.arange(self.n), handle_ids)
        if len(free) == 0:
            for i, p in handles.items():
                current[int(i)] = np.asarray(p, dtype=np.float64)
            self.current = current
            return current

        # Each inflated part is its own connected component. A small Tikhonov
        # term keeps unpinned parts from drifting, and handle weights pull pins.
        anchor = 1e-3
        system = self.L.copy().tolil()
        for i in range(self.n):
            system[i, i] += anchor
        for i in handle_ids:
            system[int(i), int(i)] += 1000.0
        solver = factorized(system.tocsc())

        for _ in range(max(1, iterations)):
            rotations = self._rotations(current)
            rhs = anchor * current
            for i in range(self.n):
                acc = np.zeros(3, dtype=np.float64)
                ri = rotations[i]
                for j in self.neighbors[i]:
                    acc += 0.5 * (ri + rotations[j]) @ (self.rest[i] - self.rest[j])
                rhs[i] += acc
            for i in handle_ids:
                current[int(i), :2] = np.asarray(handles[int(i)], dtype=np.float64)[:2]
                rhs[int(i)] += 1000.0 * current[int(i)]
            for dim in range(3):
                current[:, dim] = solver(rhs[:, dim])
            for i in handle_ids:
                current[int(i), 0] = float(handles[int(i)][0])
                current[int(i), 1] = float(handles[int(i)][1])
                if len(handles[int(i)]) > 2:
                    current[int(i), 2] = float(handles[int(i)][2])
        self.current = current
        self.apply_layering(current)
        return current

    def apply_layering(self, vertices: np.ndarray, gap: float = 1.5) -> None:
        """Push overlapping later parts in front of earlier parts along Z."""
        if self.part_ids is None or len(vertices) == 0:
            return
        parts = np.unique(self.part_ids)
        if len(parts) < 2:
            return
        for later in parts[1:]:
            later_ids = np.flatnonzero(self.part_ids == later)
            if len(later_ids) == 0:
                continue
            for earlier in parts[parts < later]:
                earlier_ids = np.flatnonzero(self.part_ids == earlier)
                if len(earlier_ids) == 0:
                    continue
                # Compare a sparse sample of the later part against the earlier sheet.
                sample = later_ids[:: max(1, len(later_ids) // 40)]
                host = vertices[earlier_ids]
                push = 0.0
                hits = 0
                for vid in sample:
                    delta = host[:, :2] - vertices[vid, :2]
                    j = int(np.argmin(np.sum(delta * delta, axis=1)))
                    if float(np.linalg.norm(delta[j])) > 8.0:
                        continue
                    hits += 1
                    need = (host[j, 2] + gap) - vertices[vid, 2]
                    if need > push:
                        push = need
                if hits and push > 0:
                    vertices[later_ids, 2] += min(push, 12.0)


def nearest_vertex(vertices: np.ndarray, x: float, y: float, max_dist: float = 18.0) -> int:
    delta = vertices[:, :2] - np.array([x, y])
    dist = np.sqrt(np.sum(delta * delta, axis=1))
    idx = int(np.argmin(dist))
    if dist[idx] > max_dist:
        return -1
    return idx
