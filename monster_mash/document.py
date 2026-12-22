"""Editable sketch document: regions, inflation, pins, and animation."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .deform import ArapSolver, nearest_vertex
from .export import write_animation_objs, write_glb, write_obj
from .reconstruct import MeshModel, reconstruct
from .regions import Stroke


@dataclass
class Pin:
    vertex: int
    x: float
    y: float
    z: float


@dataclass
class SketchDocument:
    width: int = 800
    height: int = 600
    strokes: List[Stroke] = field(default_factory=list)
    model: Optional[MeshModel] = None
    solver: Optional[ArapSolver] = None
    pins: Dict[int, Pin] = field(default_factory=dict)
    frames: List[np.ndarray] = field(default_factory=list)
    recording: bool = False

    def add_stroke(self, points: Sequence, behind: bool = False, closed: Optional[bool] = None) -> None:
        cleaned = []
        for point in points:
            if isinstance(point, dict):
                cleaned.append((float(point["x"]), float(point["y"])))
            else:
                cleaned.append((float(point[0]), float(point[1])))
        if len(cleaned) < 2:
            return
        self.strokes.append(Stroke(points=cleaned, behind=behind, closed=closed))
        self.model = None
        self.solver = None
        self.pins.clear()
        self.frames.clear()

    def clear(self) -> None:
        self.strokes.clear()
        self.model = None
        self.solver = None
        self.pins.clear()
        self.frames.clear()
        self.recording = False

    def inflate(self) -> MeshModel:
        self.model = reconstruct(self.strokes, width=self.width, height=self.height)
        self.solver = ArapSolver(self.model.rest_vertices, self.model.faces, self.model.part_ids)
        self.pins.clear()
        self.frames = [self.model.vertices.copy()]
        return self.model

    def _require_model(self) -> MeshModel:
        if self.model is None:
            return self.inflate()
        return self.model

    def add_pin(self, x: float, y: float) -> Optional[Pin]:
        model = self._require_model()
        # Screen y is canvas-down; the mesh is stored y-up.
        mesh_y = self.height - y
        idx = nearest_vertex(model.vertices, x, mesh_y)
        if idx < 0:
            return None
        pin = Pin(vertex=idx, x=float(model.vertices[idx, 0]), y=float(model.vertices[idx, 1]), z=float(model.vertices[idx, 2]))
        self.pins[idx] = pin
        return pin

    def move_pin(self, vertex: int, x: float, y: float) -> None:
        model = self._require_model()
        if self.solver is None:
            self.solver = ArapSolver(model.rest_vertices, model.faces, model.part_ids)
        mesh_y = self.height - y
        pin = self.pins.get(int(vertex))
        if pin is None:
            return
        pin.x = float(x)
        pin.y = float(mesh_y)
        handles = {p.vertex: (p.x, p.y, p.z) for p in self.pins.values()}
        model.vertices = self.solver.solve(handles, iterations=3, initial=model.vertices)
        if self.recording:
            self.frames.append(model.vertices.copy())

    def start_recording(self) -> None:
        model = self._require_model()
        self.recording = True
        self.frames = [model.vertices.copy()]

    def stop_recording(self) -> None:
        self.recording = False

    def export_obj(self, path: str) -> str:
        model = self._require_model()
        return str(write_obj(path, model.vertices, model.faces, model.colors))

    def export_glb(self, path: str) -> str:
        model = self._require_model()
        return str(write_glb(path, model.vertices, model.faces))

    def export_animation(self, directory: str) -> str:
        model = self._require_model()
        frames = self.frames or [model.vertices]
        return str(write_animation_objs(directory, frames, model.faces, model.colors))

    def mesh_payload(self) -> dict:
        model = self._require_model()
        # Send canvas-space y so the browser can draw without another flip.
        verts = model.vertices.copy()
        verts[:, 1] = self.height - verts[:, 1]
        return {
            "vertices": verts.tolist(),
            "faces": model.faces.tolist(),
            "colors": model.colors.tolist(),
            "parts": model.part_ids.tolist(),
            "pins": [
                {"vertex": p.vertex, "x": p.x, "y": self.height - p.y, "z": p.z}
                for p in self.pins.values()
            ],
            "frames": len(self.frames),
            "regions": model.region_count,
        }
