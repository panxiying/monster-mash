"""Built-in sketch used by the command line demo and tests."""

from __future__ import annotations

from typing import List

from .geometry import circle_polygon, ellipse_polygon
from .regions import Stroke


def _stroke(points, behind=False, closed=True) -> Stroke:
    return Stroke(points=[(float(x), float(y)) for x, y in points], behind=behind, closed=closed)


def demo_strokes() -> List[Stroke]:
    body = ellipse_polygon(400, 310, 120, 80, n=56)
    head = circle_polygon(400, 190, 58, n=40)
    leg_l = ellipse_polygon(340, 430, 28, 70, n=36)
    leg_r = ellipse_polygon(460, 430, 28, 70, n=36)
    arm = ellipse_polygon(530, 300, 70, 24, n=36)
    return [
        _stroke(body, closed=True),
        _stroke(head, closed=False),
        _stroke(leg_l, behind=True, closed=False),
        _stroke(leg_r, closed=False),
        _stroke(arm, closed=False),
    ]
