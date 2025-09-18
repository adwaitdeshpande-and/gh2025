"""Region of interest helpers."""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

Point = Tuple[float, float]
Polygon = List[Point]


def _point_in_polygon(point: Point, polygon: Polygon) -> bool:
    """Return True if the point lies inside the polygon (ray casting)."""

    x, y = point
    inside = False
    n = len(polygon)
    if n < 3:
        return False
    px1, py1 = polygon[0]
    for i in range(1, n + 1):
        px2, py2 = polygon[i % n]
        if min(py1, py2) < y <= max(py1, py2) and x <= max(px1, px2):
            if py1 != py2:
                xinters = (y - py1) * (px2 - px1) / (py2 - py1 + 1e-6) + px1
            else:
                xinters = px1
            if px1 == px2 or x <= xinters:
                inside = not inside
        px1, py1 = px2, py2
    return inside


class Zones:
    """Holds a dictionary of named polygon regions."""

    def __init__(self, polygons: Dict[str, Iterable[Sequence[float]]] | None = None) -> None:
        self._polygons: Dict[str, Polygon] = {}
        if polygons:
            for name, pts in polygons.items():
                self._polygons[name] = [(float(x), float(y)) for x, y in pts]

    def in_zone(self, box: Sequence[int], name: str) -> bool:
        """Check whether the box center lies inside the named zone."""

        polygon = self._polygons.get(name)
        if not polygon:
            return False
        x1, y1, x2, y2 = box
        cx = (x1 + x2) / 2.0
        cy = (y1 + y2) / 2.0
        return _point_in_polygon((cx, cy), polygon)

    @property
    def names(self) -> List[str]:
        return list(self._polygons.keys())
