"""Render a simple shaded preview of an inflated mesh."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monster_mash.demo import demo_strokes
from monster_mash.reconstruct import reconstruct


def project(vertices: np.ndarray, yaw: float = -0.8, pitch: float = 0.5) -> np.ndarray:
    centered = vertices - vertices.mean(axis=0)
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    x, y, z = centered[:, 0], centered[:, 1], centered[:, 2]
    x1 = cy * x + sy * z
    z1 = -sy * x + cy * z
    y1 = cp * y - sp * z1
    z2 = sp * y + cp * z1
    return np.stack([x1, y1, z2], axis=1)


def main() -> None:
    model = reconstruct(demo_strokes())
    proj = project(model.vertices)
    span = max(float(np.ptp(proj[:, 0])), float(np.ptp(proj[:, 1])), 1.0)
    scale = 520.0 / span
    img = Image.new("RGB", (640, 640), (255, 252, 246))
    draw = ImageDraw.Draw(img)
    faces = []
    for face in model.faces:
        z = float(proj[face, 2].mean())
        faces.append((z, face))
    faces.sort(key=lambda item: item[0])
    for z, face in faces:
        pts = []
        for vid in face:
            pts.append((320 + proj[vid, 0] * scale, 340 - proj[vid, 1] * scale))
        color = model.colors[face[0]]
        shade = max(0.35, min(1.0, 0.62 + z / 180.0))
        fill = tuple(int(max(0, min(255, c * 255 * shade))) for c in color)
        draw.polygon(pts, fill=fill)
    out = ROOT / "examples" / "demo_preview.png"
    img.save(out)
    print(out)
    print("vertices", len(model.vertices), "faces", len(model.faces))
    print("z", float(model.vertices[:, 2].min()), float(model.vertices[:, 2].max()))


if __name__ == "__main__":
    main()
