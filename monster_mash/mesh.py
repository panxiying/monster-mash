"""Region triangulation and two-sided flat meshes."""

from __future__ import annotations

from typing import List, Sequence, Tuple

import numpy as np

from .geometry import ensure_ccw, point_in_polygon, polygon_area


def _orient(a, b, c) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _point_in_triangle(p, a, b, c) -> bool:
    o1 = _orient(a, b, p)
    o2 = _orient(b, c, p)
    o3 = _orient(c, a, p)
    has_neg = (o1 < -1e-9) or (o2 < -1e-9) or (o3 < -1e-9)
    has_pos = (o1 > 1e-9) or (o2 > 1e-9) or (o3 > 1e-9)
    return not (has_neg and has_pos)


def earclip(polygon: np.ndarray) -> np.ndarray:
    poly = ensure_ccw(np.asarray(polygon, dtype=np.float64))
    n = len(poly)
    if n < 3:
        return np.zeros((0, 3), dtype=np.int32)
    idx = list(range(n))
    faces: List[Tuple[int, int, int]] = []
    guard = 0
    while len(idx) > 3 and guard < n * n:
        guard += 1
        ear_at = -1
        m = len(idx)
        for i in range(m):
            i0, i1, i2 = idx[(i - 1) % m], idx[i], idx[(i + 1) % m]
            a, b, c = poly[i0], poly[i1], poly[i2]
            if _orient(a, b, c) <= 1e-10:
                continue
            occupied = False
            for j in idx:
                if j in (i0, i1, i2):
                    continue
                if _point_in_triangle(poly[j], a, b, c):
                    occupied = True
                    break
            if occupied:
                continue
            ear_at = i
            faces.append((i0, i1, i2))
            break
        if ear_at < 0:
            break
        idx.pop(ear_at)
    if len(idx) == 3:
        faces.append((idx[0], idx[1], idx[2]))
    return np.asarray(faces, dtype=np.int32)


def _edge_key(a: int, b: int) -> Tuple[int, int]:
    return (a, b) if a < b else (b, a)


def subdivide(vertices: np.ndarray, faces: np.ndarray, max_edge: float) -> Tuple[np.ndarray, np.ndarray]:
    verts = [v.copy() for v in np.asarray(vertices, dtype=np.float64)]
    tris = [tuple(map(int, f)) for f in np.asarray(faces, dtype=np.int32)]
    max_edge = max(float(max_edge), 2.0)
    for _ in range(12):
        long_edges = {}
        for tri in tris:
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = _edge_key(a, b)
                if key in long_edges:
                    continue
                if np.linalg.norm(verts[a] - verts[b]) > max_edge:
                    mid = 0.5 * (verts[a] + verts[b])
                    long_edges[key] = len(verts)
                    verts.append(mid)
        if not long_edges:
            break
        new_tris = []
        for i0, i1, i2 in tris:
            m01 = long_edges.get(_edge_key(i0, i1))
            m12 = long_edges.get(_edge_key(i1, i2))
            m20 = long_edges.get(_edge_key(i2, i0))
            count = (m01 is not None) + (m12 is not None) + (m20 is not None)
            if count == 0:
                new_tris.append((i0, i1, i2))
            elif count == 3:
                new_tris.extend([(i0, m01, m20), (m01, i1, m12), (m20, m12, i2), (m01, m12, m20)])
            elif count == 1:
                if m01 is not None:
                    new_tris.extend([(i0, m01, i2), (m01, i1, i2)])
                elif m12 is not None:
                    new_tris.extend([(i1, m12, i0), (m12, i2, i0)])
                else:
                    new_tris.extend([(i2, m20, i1), (m20, i0, i1)])
            else:
                # Two splits: cut the unsplit corner toward both midpoints.
                if m01 is None:
                    new_tris.extend([(i1, m12, i0), (m12, i2, m20), (m12, m20, i0)])
                elif m12 is None:
                    new_tris.extend([(i2, m20, i1), (m20, i0, m01), (m20, m01, i1)])
                else:
                    new_tris.extend([(i0, m01, i2), (m01, i1, m12), (m01, m12, i2)])
        tris = new_tris
    return np.asarray(verts, dtype=np.float64), np.asarray(tris, dtype=np.int32)


def triangulate_region(boundary: np.ndarray, max_edge: float = 10.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    boundary = ensure_ccw(np.asarray(boundary, dtype=np.float64))
    faces = earclip(boundary)
    if len(faces) == 0:
        raise RuntimeError("failed to triangulate region")
    verts, faces = subdivide(boundary, faces, max_edge=max_edge)
    # Boundary vertices stay at the front of the array after subdivision only if
    # we recompute which vertices lie on the polygon. Subdivision midpoints on
    # boundary edges are also boundary vertices.
    on_boundary = np.zeros(len(verts), dtype=bool)
    n0 = len(boundary)
    on_boundary[:n0] = True
    for i in range(n0, len(verts)):
        p = verts[i]
        for k in range(n0):
            a = boundary[k]
            b = boundary[(k + 1) % n0]
            ab = b - a
            denom = float(np.dot(ab, ab))
            if denom < 1e-12:
                continue
            t = float(np.dot(p - a, ab) / denom)
            if 0.0 <= t <= 1.0 and np.linalg.norm(p - (a + t * ab)) < 1e-4:
                on_boundary[i] = True
                break
    return verts, faces, on_boundary


def build_two_sided(
    boundary: np.ndarray,
    merge_flags: np.ndarray,
    max_edge: float = 10.0,
) -> dict:
    flat_v, flat_f, on_boundary = triangulate_region(boundary, max_edge=max_edge)
    n = len(flat_v)
    # Classify original boundary samples, then propagate to subdivided boundary vertices.
    merge_boundary = np.zeros(n, dtype=bool)
    silhouette = np.zeros(n, dtype=bool)
    bcount = len(boundary)
    for i in range(n):
        if not on_boundary[i]:
            continue
        # Nearest original boundary sample decides the merge flag.
        d = np.linalg.norm(boundary - flat_v[i], axis=1)
        nearest = int(np.argmin(d))
        # Also look at neighbors so subdivided connection points stay marked.
        marked = bool(merge_flags[nearest] or merge_flags[(nearest - 1) % bcount] or merge_flags[(nearest + 1) % bcount])
        if marked and d[nearest] <= max_edge:
            merge_boundary[i] = True
        # The whole outline, including the hidden connection edge, stays shared
        # by the front and back sheets so each part inflates into a closed solid.
        silhouette[i] = True

    # Shared boundary and duplicated interior vertices.
    front_extra = np.flatnonzero(~silhouette)
    back_extra = front_extra.copy()
    vertices = [np.array([p[0], p[1], 0.0]) for p in flat_v[silhouette]]
    sil_ids = np.flatnonzero(silhouette)
    sil_map = {int(src): i for i, src in enumerate(sil_ids)}

    front_map = dict(sil_map)
    for src in front_extra:
        front_map[int(src)] = len(vertices)
        vertices.append(np.array([flat_v[src, 0], flat_v[src, 1], 0.0]))
    back_map = dict(sil_map)
    for src in back_extra:
        back_map[int(src)] = len(vertices)
        vertices.append(np.array([flat_v[src, 0], flat_v[src, 1], 0.0]))

    faces = []
    front_faces = []
    back_faces = []
    for a, b, c in flat_f:
        ff = [front_map[int(a)], front_map[int(b)], front_map[int(c)]]
        bf = [back_map[int(a)], back_map[int(c)], back_map[int(b)]]
        front_faces.append(ff)
        back_faces.append(bf)
        faces.append(ff)
        faces.append(bf)

    vertices = np.asarray(vertices, dtype=np.float64)
    faces = np.asarray(faces, dtype=np.int32)
    front_ids = np.asarray(sorted(set(front_map.values())), dtype=np.int32)
    back_ids = np.asarray(sorted(set(list(back_map.values())) - set(sil_map.values())), dtype=np.int32)
    silhouette_ids = np.asarray(sorted(sil_map.values()), dtype=np.int32)
    merge_front = np.asarray([front_map[int(i)] for i in np.flatnonzero(merge_boundary)], dtype=np.int32)
    merge_back = np.asarray([back_map[int(i)] for i in np.flatnonzero(merge_boundary)], dtype=np.int32)
    return {
        "vertices": vertices,
        "faces": faces,
        "front_ids": front_ids,
        "back_ids": np.concatenate([silhouette_ids, back_ids]) if len(back_ids) else silhouette_ids,
        "silhouette": silhouette_ids,
        "merge_front": merge_front,
        "merge_back": merge_back,
        "front_faces": np.asarray(front_faces, dtype=np.int32),
        "back_faces": np.asarray(back_faces, dtype=np.int32),
        "flat_vertices": flat_v,
        "point_in_region": lambda p, poly=boundary: point_in_polygon(p, poly),
        "area": abs(polygon_area(boundary)),
    }
