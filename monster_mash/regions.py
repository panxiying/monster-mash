"""Turn sketch strokes into ordered filled regions."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .geometry import ensure_ccw, polygon_area, resample_polyline


NEUMANN = 64
OUTLINE = 0
BACKGROUND = 255


@dataclass
class Stroke:
    points: List[Tuple[float, float]]
    behind: bool = False
    closed: Optional[bool] = None
    thickness: int = 3


@dataclass
class Region:
    region_id: int
    outline: np.ndarray
    mask: np.ndarray
    merge_mask: np.ndarray
    behind: bool
    color: Tuple[int, int, int]
    inflation: float = 1.0
    boundary: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    merge_flags: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=bool))


def _stroke_closed(stroke: Stroke, close_tol: float = 14.0) -> bool:
    if stroke.closed is not None:
        return bool(stroke.closed)
    pts = np.asarray(stroke.points, dtype=np.float64)
    if len(pts) < 3:
        return False
    return float(np.linalg.norm(pts[0] - pts[-1])) <= close_tol


def _draw_polyline(draw: ImageDraw.ImageDraw, points: np.ndarray, fill: int, width: int, close: bool) -> None:
    if len(points) < 2:
        return
    xy = [(float(p[0]), float(p[1])) for p in points]
    draw.line(xy, fill=fill, width=width, joint="curve")
    if close:
        draw.line([xy[-1], xy[0]], fill=fill, width=width)


def rasterize_region(stroke: Stroke, width: int, height: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    pts = np.asarray(stroke.points, dtype=np.float64)
    if len(pts) < 2:
        raise ValueError("stroke needs at least two points")
    closed = _stroke_closed(stroke)
    outline_img = Image.new("L", (width, height), BACKGROUND)
    draw = ImageDraw.Draw(outline_img)
    _draw_polyline(draw, pts, OUTLINE, max(1, stroke.thickness), closed)
    merge = np.zeros((height, width), dtype=bool)
    if not closed:
        # Open strokes are completed by a hidden connection segment, matching
        # Monster Mash Neumann outlines. That segment is the stitching curve.
        conn = Image.new("L", (width, height), 0)
        conn_draw = ImageDraw.Draw(conn)
        _draw_polyline(conn_draw, np.vstack([pts[-1], pts[0]]), 255, max(1, stroke.thickness + 1), False)
        merge = np.asarray(conn) > 0
        _draw_polyline(draw, np.vstack([pts[-1], pts[0]]), NEUMANN, max(1, stroke.thickness), False)

    outline = np.asarray(outline_img)
    region_img = Image.fromarray(outline.copy())
    # Flood the exterior. Remaining non-exterior pixels become the filled region.
    flood = region_img.copy()
    ImageDraw.floodfill(flood, (0, 0), 128)
    filled = np.asarray(flood)
    mask = filled != 128
    # Keep the drawn stroke inside the region.
    mask |= outline != BACKGROUND
    if mask[0, 0] or mask[0, -1] or mask[-1, 0] or mask[-1, -1]:
        # The stroke touched the canvas border, so the exterior fill leaked.
        mask = _fill_from_stroke(outline, closed, pts)
    return outline, mask.astype(bool), merge


def _fill_from_stroke(outline: np.ndarray, closed: bool, pts: np.ndarray) -> np.ndarray:
    h, w = outline.shape
    img = Image.new("L", (w, h), 0)
    draw = ImageDraw.Draw(img)
    poly = [(float(p[0]), float(p[1])) for p in pts]
    if not closed:
        poly.append(poly[0])
    if len(poly) >= 3:
        draw.polygon(poly, fill=255)
    return np.asarray(img) > 0


def trace_boundary(mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    start = None
    for y in range(h):
        xs = np.flatnonzero(mask[y])
        if len(xs):
            start = (int(xs[0]), y)
            break
    if start is None:
        return np.zeros((0, 2), dtype=np.float64)

    # Clockwise Moore neighborhood, starting from the left.
    nbrs = [(-1, 0), (-1, -1), (0, -1), (1, -1), (1, 0), (1, 1), (0, 1), (-1, 1)]
    boundary = [start]
    prev_dir = 0
    x, y = start
    for _ in range(h * w * 2):
        found = False
        for k in range(8):
            idx = (prev_dir + k) % 8
            dx, dy = nbrs[idx]
            nx, ny = x + dx, y + dy
            if 0 <= nx < w and 0 <= ny < h and mask[ny, nx]:
                x, y = nx, ny
                # Next search starts from the neighbor two steps behind the entry direction.
                prev_dir = (idx + 6) % 8
                found = True
                break
        if not found:
            break
        if (x, y) == start and len(boundary) > 8:
            break
        boundary.append((x, y))
    pts = np.asarray(boundary, dtype=np.float64)
    if len(pts) > 1 and np.linalg.norm(pts[0] - pts[-1]) < 1e-6:
        pts = pts[:-1]
    return pts


def build_regions(
    strokes: Sequence[Stroke],
    width: int,
    height: int,
    spacing: float = 5.0,
    smooth_iters: int = 2,
) -> List[Region]:
    palette = [
        (231, 111, 81),
        (42, 157, 143),
        (233, 196, 106),
        (38, 70, 83),
        (244, 162, 97),
        (69, 123, 157),
        (168, 218, 220),
        (29, 53, 87),
    ]
    built: List[Tuple[Stroke, np.ndarray, np.ndarray, np.ndarray]] = []
    for stroke in strokes:
        if len(stroke.points) < 2:
            continue
        outline, mask, merge = rasterize_region(stroke, width, height)
        if int(mask.sum()) < 30:
            continue
        built.append((stroke, outline, mask, merge))

    # Draw order is back-to-front. A right-button stroke is inserted behind.
    ordered: List[Tuple[Stroke, np.ndarray, np.ndarray, np.ndarray]] = []
    for item in built:
        if item[0].behind:
            ordered.insert(0, item)
        else:
            ordered.append(item)

    regions: List[Region] = []
    for i, (stroke, outline, mask, merge) in enumerate(ordered):
        boundary = trace_boundary(mask)
        if len(boundary) < 8:
            continue
        from .geometry import chaikin

        if smooth_iters:
            boundary = chaikin(boundary, iterations=smooth_iters, closed=True)
        boundary = resample_polyline(boundary, spacing=spacing, closed=True)
        boundary = ensure_ccw(boundary)
        if abs(polygon_area(boundary)) < 20:
            continue
        flags = []
        for x, y in boundary:
            xi = int(np.clip(round(x), 0, width - 1))
            yi = int(np.clip(round(y), 0, height - 1))
            flags.append(bool(merge[max(0, yi - 2) : yi + 3, max(0, xi - 2) : xi + 3].any()))
        regions.append(
            Region(
                region_id=i,
                outline=outline,
                mask=mask,
                merge_mask=merge,
                behind=stroke.behind,
                color=palette[i % len(palette)],
                boundary=boundary,
                merge_flags=np.asarray(flags, dtype=bool),
            )
        )
    # Reindex after any skipped strokes.
    for i, region in enumerate(regions):
        region.region_id = i
        region.color = palette[i % len(palette)]
    return regions
