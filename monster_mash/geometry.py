"""2D geometry helpers used by region tracing and triangulation."""

from __future__ import annotations

import math
from typing import Iterable, List, Sequence, Tuple

import numpy as np

Point = Tuple[float, float]


def as_points(points: Sequence[Sequence[float]]) -> np.ndarray:
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("points must be an Nx2 array")
    return arr


def polyline_length(points: np.ndarray) -> float:
    if len(points) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(points, axis=0), axis=1).sum())


def resample_polyline(points: np.ndarray, spacing: float, closed: bool = False) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    if len(pts) == 0:
        return pts
    if closed and (len(pts) < 2 or np.linalg.norm(pts[0] - pts[-1]) > 1e-6):
        pts = np.vstack([pts, pts[0]])
    if len(pts) < 2:
        return pts[:1]
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = float(seg.sum())
    if total < 1e-8:
        return pts[:1]
    spacing = max(float(spacing), 1.0)
    count = max(3 if closed else 2, int(round(total / spacing)))
    targets = np.linspace(0.0, total, count, endpoint=not closed)
    cum = np.concatenate([[0.0], np.cumsum(seg)])
    out = []
    j = 0
    for t in targets:
        while j + 1 < len(cum) - 1 and cum[j + 1] < t:
            j += 1
        span = cum[j + 1] - cum[j]
        a = 0.0 if span < 1e-12 else (t - cum[j]) / span
        out.append((1.0 - a) * pts[j] + a * pts[j + 1])
    result = np.asarray(out, dtype=np.float64)
    if closed and len(result) > 1 and np.linalg.norm(result[0] - result[-1]) < 1e-6:
        result = result[:-1]
    return result


def polygon_area(points: np.ndarray) -> float:
    if len(points) < 3:
        return 0.0
    x = points[:, 0]
    y = points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def ensure_ccw(points: np.ndarray) -> np.ndarray:
    if polygon_area(points) < 0:
        return points[::-1].copy()
    return points


def point_in_polygon(point: Sequence[float], polygon: np.ndarray) -> bool:
    x, y = float(point[0]), float(point[1])
    inside = False
    n = len(polygon)
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i]
        xj, yj = polygon[j]
        intersects = ((yi > y) != (yj > y)) and (
            x < (xj - xi) * (y - yi) / ((yj - yi) if abs(yj - yi) > 1e-15 else 1e-15) + xi
        )
        if intersects:
            inside = not inside
        j = i
    return inside


def dist_point_segment(point: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return float(np.linalg.norm(point - a))
    t = float(np.clip(np.dot(point - a, ab) / denom, 0.0, 1.0))
    return float(np.linalg.norm(point - (a + t * ab)))


def circle_polygon(cx: float, cy: float, radius: float, n: int = 48) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([cx + radius * np.cos(ang), cy + radius * np.sin(ang)], axis=1)


def ellipse_polygon(cx: float, cy: float, rx: float, ry: float, n: int = 48) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    return np.stack([cx + rx * np.cos(ang), cy + ry * np.sin(ang)], axis=1)


def chaikin(points: np.ndarray, iterations: int = 2, closed: bool = True) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    for _ in range(max(0, iterations)):
        if len(pts) < 3:
            break
        nxt = []
        limit = len(pts) if closed else len(pts) - 1
        if not closed:
            nxt.append(pts[0])
        for i in range(limit):
            p = pts[i]
            q = pts[(i + 1) % len(pts)]
            nxt.append(0.75 * p + 0.25 * q)
            nxt.append(0.25 * p + 0.75 * q)
        if not closed:
            nxt.append(pts[-1])
        pts = np.asarray(nxt, dtype=np.float64)
    return pts


def bbox(points: np.ndarray) -> Tuple[float, float, float, float]:
    return (
        float(points[:, 0].min()),
        float(points[:, 1].min()),
        float(points[:, 0].max()),
        float(points[:, 1].max()),
    )


def unique_rows(points: np.ndarray, tol: float = 1e-4) -> np.ndarray:
    if len(points) == 0:
        return points
    kept: List[np.ndarray] = []
    for p in points:
        if not kept or min(np.linalg.norm(p - q) for q in kept) > tol:
            kept.append(p)
    return np.asarray(kept, dtype=np.float64)
