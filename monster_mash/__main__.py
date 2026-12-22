"""Command line entry for the Python Monster Mash port."""

from __future__ import annotations

import argparse
from pathlib import Path

from .demo import demo_strokes
from .document import SketchDocument
from .server import serve


def main() -> None:
    parser = argparse.ArgumentParser(description="Monster Mash Python")
    sub = parser.add_subparsers(dest="cmd", required=True)

    serve_p = sub.add_parser("serve", help="open the sketch editor")
    serve_p.add_argument("--host", default="127.0.0.1")
    serve_p.add_argument("--port", type=int, default=8765)

    demo_p = sub.add_parser("demo", help="inflate the built-in character and export it")
    demo_p.add_argument("-o", "--output", default="examples/demo.obj")
    demo_p.add_argument("--glb", default="")

    args = parser.parse_args()
    if args.cmd == "serve":
        serve(args.host, args.port)
        return

    doc = SketchDocument()
    for stroke in demo_strokes():
        doc.add_stroke(stroke.points, behind=stroke.behind, closed=stroke.closed)
    model = doc.inflate()
    out = Path(args.output)
    doc.export_obj(str(out))
    if args.glb:
        doc.export_glb(args.glb)
    print(f"regions={model.region_count} vertices={len(model.vertices)} faces={len(model.faces)}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
