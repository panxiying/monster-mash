import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from monster_mash.demo import demo_strokes
from monster_mash.document import SketchDocument
from monster_mash.geometry import circle_polygon
from monster_mash.mesh import earclip, triangulate_region
from monster_mash.reconstruct import reconstruct


class PipelineTest(unittest.TestCase):
    def test_earclip_square(self):
        square = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        faces = earclip(square)
        self.assertEqual(len(faces), 2)

    def test_circle_triangulation(self):
        boundary = circle_polygon(0, 0, 40, n=36)
        verts, faces, on_boundary = triangulate_region(boundary, max_edge=12)
        self.assertGreater(len(verts), 20)
        self.assertGreater(len(faces), 20)
        self.assertTrue(on_boundary[:36].all())

    def test_single_region_inflates(self):
        stroke = demo_strokes()[0]
        model = reconstruct([stroke], width=800, height=600)
        self.assertGreater(len(model.vertices), 30)
        self.assertGreater(float(model.vertices[:, 2].max()), 2.0)
        self.assertLess(float(model.vertices[:, 2].min()), -2.0)
        self.assertTrue((model.faces >= 0).all())
        self.assertTrue((model.faces < len(model.vertices)).all())

    def test_demo_character_exports(self):
        doc = SketchDocument()
        for stroke in demo_strokes():
            doc.add_stroke(stroke.points, behind=stroke.behind, closed=stroke.closed)
        model = doc.inflate()
        self.assertGreaterEqual(model.region_count, 4)
        self.assertGreater(len(model.faces), 100)
        with tempfile.TemporaryDirectory() as tmp:
            obj = Path(tmp) / "demo.obj"
            glb = Path(tmp) / "demo.glb"
            doc.export_obj(str(obj))
            doc.export_glb(str(glb))
            self.assertGreater(obj.stat().st_size, 100)
            self.assertGreater(glb.stat().st_size, 100)

    def test_pin_drag_moves_mesh(self):
        doc = SketchDocument()
        stroke = demo_strokes()[0]
        doc.add_stroke(stroke.points, closed=True)
        model = doc.inflate()
        # Pick a front-facing interior vertex near the body center.
        target = int(((model.vertices[:, 0] - 400) ** 2 + (model.vertices[:, 1] - (600 - 310)) ** 2).argmin())
        before = model.vertices.copy()
        pin = doc.add_pin(float(before[target, 0]), float(600 - before[target, 1]))
        self.assertIsNotNone(pin)
        doc.move_pin(pin.vertex, float(before[target, 0] + 25), float(600 - before[target, 1]))
        moved = float(((doc.model.vertices - before) ** 2).sum() ** 0.5)
        self.assertGreater(moved, 1.0)


if __name__ == "__main__":
    unittest.main()
