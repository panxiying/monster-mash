"""Poisson inflation of a flat two-sided mesh."""

from __future__ import annotations

import numpy as np
from scipy.sparse.linalg import spsolve

from .laplacian import cotangent_laplacian, vertex_mass


def inflate_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    pinned: np.ndarray,
    signed_amount: np.ndarray,
) -> np.ndarray:
    """Solve a Dirichlet Poisson problem and map the height to a rounded profile.

    `signed_amount` is positive on the front sheet and negative on the back sheet.
    Silhouette vertices listed in `pinned` stay on the drawing plane.
    """
    v = np.asarray(vertices, dtype=np.float64).copy()
    n = len(v)
    pinned = np.unique(np.asarray(pinned, dtype=np.int32))
    free = np.setdiff1d(np.arange(n), pinned, assume_unique=False)
    if len(free) == 0:
        return v

    L = cotangent_laplacian(v, faces)
    mass = vertex_mass(v, faces)
    rhs = mass * np.asarray(signed_amount, dtype=np.float64)
    Lff = L[free][:, free]
    # Cotangent Laplacian assembled here is positive semidefinite.
    rhs_f = rhs[free] - L[free][:, pinned] @ v[pinned, 2]
    z_free = spsolve(Lff.tocsc(), rhs_f)
    z = np.zeros(n, dtype=np.float64)
    z[free] = np.asarray(z_free, dtype=np.float64).reshape(-1)
    z[pinned] = 0.0

    # Monster Mash replaces the raw Poisson height by a signed square root so
    # the cross-section becomes closer to a semi-ellipse. The peak thickness is
    # then scaled to a fraction of the drawing size, independent of mesh density.
    scale = float(np.max(np.abs(z)))
    if scale > 1e-8:
        shaped = np.sign(z) * np.sqrt(np.abs(z))
        xy_span = float(max(np.ptp(v[:, 0]), np.ptp(v[:, 1]), 1.0))
        peak = float(np.max(np.abs(signed_amount))) if len(signed_amount) else 1.0
        target = max(6.0, 0.10 * xy_span * max(peak, 0.25))
        current = float(np.max(np.abs(shaped)))
        if current > 1e-8:
            shaped *= target / current
        z = shaped
    v[:, 2] = z
    return v
