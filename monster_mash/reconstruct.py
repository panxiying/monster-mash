"""Assemble regions into an inflated, stitched Monster Mash mesh."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

import numpy as np

from .inflate import inflate_mesh
from .mesh import build_two_sided
from .regions import Region, Stroke, build_regions


@dataclass
class MeshModel:
    vertices: np.ndarray
    faces: np.ndarray
    colors: np.ndarray
    part_ids: np.ndarray
    region_count: int
    silhouette: np.ndarray
    rest_vertices: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))

    def copy_vertices(self) -> np.ndarray:
        return self.vertices.copy()


def _append_mesh(meshes: List[dict]) -> dict:
    verts = []
    faces = []
    colors = []
    parts = []
    silhouette = []
    offset = 0
    region_ranges = []
    for mesh in meshes:
        v = mesh["vertices"]
        f = mesh["faces"] + offset
        verts.append(v)
        faces.append(f)
        colors.append(np.tile(np.asarray(mesh["color"], dtype=np.float64), (len(v), 1)))
        parts.append(np.full(len(v), mesh["region_id"], dtype=np.int32))
        silhouette.append(mesh["silhouette"] + offset)
        region_ranges.append(
            {
                "offset": offset,
                "count": len(v),
                "front_ids": mesh["front_ids"] + offset,
                "back_ids": mesh["back_ids"] + offset,
                "merge_front": mesh["merge_front"] + offset,
                "merge_back": mesh["merge_back"] + offset,
                "silhouette": mesh["silhouette"] + offset,
                "region_id": mesh["region_id"],
                "mask": mesh["mask"],
            }
        )
        offset += len(v)
    return {
        "vertices": np.vstack(verts),
        "faces": np.vstack(faces),
        "colors": np.vstack(colors),
        "parts": np.concatenate(parts),
        "silhouette": np.concatenate(silhouette) if silhouette else np.zeros((0,), dtype=np.int32),
        "regions": region_ranges,
    }


def _nearest(vertices: np.ndarray, candidates: np.ndarray, point: np.ndarray) -> Optional[int]:
    if len(candidates) == 0:
        return None
    delta = vertices[candidates][:, :2] - point[:2]
    idx = int(np.argmin(np.sum(delta * delta, axis=1)))
    return int(candidates[idx])


def _weld(vertices: np.ndarray, faces: np.ndarray, pairs: List[tuple]) -> tuple:
    if not pairs:
        return vertices, faces, np.arange(len(vertices))
    parent = np.arange(len(vertices))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for keep, remove in pairs:
        a, b = find(int(keep)), find(int(remove))
        if a == b:
            continue
        # Keep the host vertex and move it to the average position.
        vertices[a] = 0.5 * (vertices[a] + vertices[b])
        parent[b] = a

    remap = np.array([find(i) for i in range(len(vertices))], dtype=np.int32)
    used = np.unique(remap)
    compact = -np.ones(len(vertices), dtype=np.int32)
    compact[used] = np.arange(len(used), dtype=np.int32)
    new_v = vertices[used]
    new_f = compact[remap[faces]]
    # Drop degenerate faces created by welding.
    ok = (new_f[:, 0] != new_f[:, 1]) & (new_f[:, 1] != new_f[:, 2]) & (new_f[:, 2] != new_f[:, 0])
    return new_v, new_f[ok], compact[remap]


def _host_side_ids(region_info: dict, side: str) -> np.ndarray:
    if side == "front":
        return np.unique(np.concatenate([region_info["front_ids"], region_info["silhouette"]]))
    return np.unique(np.concatenate([region_info["back_ids"], region_info["silhouette"]]))


def reconstruct(
    strokes: Sequence[Stroke],
    width: int = 800,
    height: int = 600,
    spacing: float = 7.5,
    max_edge: float = 16.0,
    inflation: float = 1.0,
) -> MeshModel:
    regions = build_regions(strokes, width, height, spacing=spacing)
    if not regions:
        raise RuntimeError("no drawable region")

    built = []
    for region in regions:
        mesh = build_two_sided(region.boundary, region.merge_flags, max_edge=max_edge)
        mesh["color"] = np.asarray(region.color, dtype=np.float64) / 255.0
        mesh["region_id"] = region.region_id
        mesh["mask"] = region.mask
        mesh["region"] = region
        built.append(mesh)

    assembled = _append_mesh(built)
    vertices = assembled["vertices"]
    faces = assembled["faces"]

    # Front vertices inflate toward +Z, back vertices toward -Z. The shared
    # silhouette stays on the drawing plane, as in the original Poisson solve.
    signed = np.zeros(len(vertices), dtype=np.float64)
    pinned = assembled["silhouette"].copy()
    for info, mesh in zip(assembled["regions"], built):
        amount = inflation * (0.85 + 0.15 * np.sqrt(max(mesh["area"], 1.0)) / 20.0)
        signed[info["front_ids"]] = amount
        back_only = np.setdiff1d(info["back_ids"], info["silhouette"])
        signed[back_only] = -amount
        signed[info["silhouette"]] = 0.0
    vertices = inflate_mesh(vertices, faces, pinned, signed)

    # Attach each later part to the nearest earlier part it overlaps.
    pairs = []
    for i, info in enumerate(assembled["regions"]):
        region: Region = built[i]["region"]
        if len(info["merge_front"]) == 0 and len(region.merge_flags) == 0:
            # Closed strokes can still overlap; connect them when the boundary
            # lies inside an earlier region.
            pass
        host = None
        for j in range(i - 1, -1, -1):
            host_mask = assembled["regions"][j]["mask"]
            samples = region.boundary[:: max(1, len(region.boundary) // 40)]
            hits = 0
            for x, y in samples:
                xi = int(np.clip(round(x), 0, width - 1))
                yi = int(np.clip(round(y), 0, height - 1))
                if host_mask[yi, xi]:
                    hits += 1
            if hits >= 2:
                host = j
                break
        if host is None:
            continue
        host_info = assembled["regions"][host]
        # A part drawn later sits in front, so its front sheet stitches to the
        # host front. A part inserted behind stitches on the back sheet.
        if region.behind:
            child_ids = info["merge_back"] if len(info["merge_back"]) else info["silhouette"]
            host_ids = _host_side_ids(host_info, "back")
        else:
            child_ids = info["merge_front"] if len(info["merge_front"]) else np.zeros((0,), dtype=np.int32)
            if len(child_ids) == 0:
                # Fall back to silhouette samples that fall inside the host.
                child_ids = []
                for vid in info["silhouette"]:
                    x, y = vertices[vid, 0], vertices[vid, 1]
                    xi = int(np.clip(round(x), 0, width - 1))
                    yi = int(np.clip(round(y), 0, height - 1))
                    if host_info["mask"][yi, xi]:
                        child_ids.append(int(vid))
                child_ids = np.asarray(child_ids, dtype=np.int32)
            host_ids = _host_side_ids(host_info, "front")
        for vid in child_ids:
            match = _nearest(vertices, host_ids, vertices[vid])
            if match is None:
                continue
            if np.linalg.norm(vertices[match, :2] - vertices[vid, :2]) <= max_edge * 1.8:
                # Snap the child connection onto the host surface. Both parts
                # stay closed, so the seam does not tear either mesh.
                vertices[int(vid)] = vertices[match]

    colors = assembled["colors"]
    parts = assembled["parts"]
    silhouette = assembled["silhouette"]

    # Convert from canvas y-down to a y-up model for export and viewing.
    vertices = vertices.copy()
    vertices[:, 1] = height - vertices[:, 1]
    return MeshModel(
        vertices=vertices,
        faces=faces,
        colors=colors,
        part_ids=parts,
        region_count=len(regions),
        silhouette=np.asarray(silhouette, dtype=np.int32),
        rest_vertices=vertices.copy(),
    )
