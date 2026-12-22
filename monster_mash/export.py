"""Export the current mesh as OBJ or a minimal GLB."""

from __future__ import annotations

import json
import struct
from pathlib import Path
from typing import Optional, Sequence, Union

import numpy as np


def write_obj(path: Union[str, Path], vertices: np.ndarray, faces: np.ndarray, colors: Optional[np.ndarray] = None) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    with path.open("w", encoding="utf-8") as out:
        out.write("# Monster Mash Python export\n")
        for i, p in enumerate(v):
            if colors is None:
                out.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f}\n")
            else:
                c = colors[i]
                out.write(f"v {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {c[0]:.4f} {c[1]:.4f} {c[2]:.4f}\n")
        for tri in f:
            out.write(f"f {int(tri[0]) + 1} {int(tri[1]) + 1} {int(tri[2]) + 1}\n")
    return path


def _pad4(data: bytes) -> bytes:
    pad = (4 - (len(data) % 4)) % 4
    return data + (b"\x00" * pad)


def write_glb(path: Union[str, Path], vertices: np.ndarray, faces: np.ndarray) -> Path:
    """Write a single-mesh GLB with positions and triangle indices."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(vertices, dtype=np.float32)
    f = np.asarray(faces, dtype=np.uint32).reshape(-1)
    v_bytes = v.tobytes()
    f_bytes = f.tobytes()
    blob = v_bytes + f_bytes
    blob_padded = _pad4(blob)
    mins = v.min(axis=0).tolist()
    maxs = v.max(axis=0).tolist()
    gltf = {
        "asset": {"version": "2.0", "generator": "monster-mash-python"},
        "buffers": [{"byteLength": len(blob)}],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(v_bytes), "target": 34962},
            {"buffer": 0, "byteOffset": len(v_bytes), "byteLength": len(f_bytes), "target": 34963},
        ],
        "accessors": [
            {
                "bufferView": 0,
                "componentType": 5126,
                "count": int(len(v)),
                "type": "VEC3",
                "min": mins,
                "max": maxs,
            },
            {
                "bufferView": 1,
                "componentType": 5125,
                "count": int(len(f)),
                "type": "SCALAR",
            },
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1, "mode": 4}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
    }
    json_bytes = _pad4(json.dumps(gltf, separators=(",", ":")).encode("utf-8"))
    total = 12 + 8 + len(json_bytes) + 8 + len(blob_padded)
    with path.open("wb") as out:
        out.write(struct.pack("<4sII", b"glTF", 2, total))
        out.write(struct.pack("<I4s", len(json_bytes), b"JSON"))
        out.write(json_bytes)
        out.write(struct.pack("<I4s", len(blob_padded), b"BIN\x00"))
        out.write(blob_padded)
    return path


def write_animation_objs(
    directory: Union[str, Path],
    frames: Sequence[np.ndarray],
    faces: np.ndarray,
    colors: Optional[np.ndarray] = None,
) -> Path:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for i, verts in enumerate(frames):
        write_obj(directory / f"frame_{i:04d}.obj", verts, faces, colors)
    return directory
