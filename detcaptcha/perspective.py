"""Standard projective (homography) transform and de Casteljau cubic Bezier subdivision.

Implemented purely from standard textbook computational geometry:
- Unit square [0, 1]^2 -> arbitrary quadrilateral (p0, p1, p2, p3) closed-form homography
  (Heckbert 1989, "Fundamentals of Texture Mapping and Image Warping").
- Adaptive de Casteljau subdivision for cubic Bezier curves based on control-point flatness.
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

Point = tuple[float, float]
Rect = tuple[float, float, float, float]


def homography_from_rect(src_rect: Rect, dest: Sequence[Point]) -> tuple[float, ...]:
    """Return 8-parameter projective transform mapping src_rect=(x, y, w, h) to dest=[tl, tr, bl, br].

    Maps normalized (u, v) in [0, 1]^2 to:
        X = (a*u + b*v + c) / (g*u + h*v + 1)
        Y = (d*u + e*v + f) / (g*u + h*v + 1)
    """
    if len(dest) != 4:
        raise ValueError(f'dest must have 4 corner points, got {len(dest)}')
    (x0, y0), (x1, y1), (x2, y2), (x3, y3) = dest
    # Corner ordering: p0=top-left (0,0), p1=top-right (1,0), p2=bottom-left (0,1), p3=bottom-right (1,1)
    dx1 = x1 - x3
    dx2 = x2 - x3
    dx3 = x0 - x1 - x2 + x3
    dy1 = y1 - y3
    dy2 = y2 - y3
    dy3 = y0 - y1 - y2 + y3
    denom = dx1 * dy2 - dx2 * dy1
    if abs(denom) < 1e-12:
        g = 0.0
        h = 0.0
    else:
        g = (dx3 * dy2 - dx2 * dy3) / denom
        h = (dx1 * dy3 - dx3 * dy1) / denom
    a = x1 - x0 + g * x1
    b = x2 - x0 + h * x2
    c = x0
    d = y1 - y0 + g * y1
    e = y2 - y0 + h * y2
    f = y0
    rx, ry, rw, rh = src_rect
    if rw == 0.0 or rh == 0.0:
        raise ValueError('src_rect width and height must be non-zero')
    return (rx, ry, rw, rh, a, b, c, d, e, f, g, h)


def project_point(H: Sequence[float], p: Point) -> Point:
    """Project a single 2D point through homography H."""
    rx, ry, rw, rh, a, b, c, d, e, f, g, h = H
    u = (p[0] - rx) / rw
    v = (p[1] - ry) / rh
    w = g * u + h * v + 1.0
    if abs(w) < 1e-12:
        w = 1e-12 if w >= 0 else -1e-12
    return ((a * u + b * v + c) / w, (d * u + e * v + f) / w)


def _cubic_flatness_sq(p0: Point, p1: Point, p2: Point, p3: Point) -> float:
    """Upper bound on squared perpendicular distance from interior control points to chord p0-p3."""
    ux = 3.0 * p1[0] - 2.0 * p0[0] - p3[0]
    uy = 3.0 * p1[1] - 2.0 * p0[1] - p3[1]
    vx = 3.0 * p2[0] - 2.0 * p3[0] - p0[0]
    vy = 3.0 * p2[1] - 2.0 * p3[1] - p0[1]
    return max(ux * ux, vx * vx) + max(uy * uy, vy * vy)


def flatten_cubic(
    p0: Point,
    p1: Point,
    p2: Point,
    p3: Point,
    *,
    flatness: float = 0.5,
    max_depth: int = 8,
) -> list[Point]:
    """Subdivide cubic Bezier (p0, p1, p2, p3) via de Casteljau algorithm; returns points excluding p0."""
    # Wang/Hain flatness bound: max_err^2 <= _cubic_flatness_sq / 16
    tol_sq = 16.0 * flatness * flatness
    out: list[Point] = []

    def rec(q0: Point, q1: Point, q2: Point, q3: Point, depth: int) -> None:
        if depth <= 0 or _cubic_flatness_sq(q0, q1, q2, q3) <= tol_sq:
            out.append(q3)
            return
        m01 = ((q0[0] + q1[0]) * 0.5, (q0[1] + q1[1]) * 0.5)
        m12 = ((q1[0] + q2[0]) * 0.5, (q1[1] + q2[1]) * 0.5)
        m23 = ((q2[0] + q3[0]) * 0.5, (q2[1] + q3[1]) * 0.5)
        m012 = ((m01[0] + m12[0]) * 0.5, (m01[1] + m12[1]) * 0.5)
        m123 = ((m12[0] + m23[0]) * 0.5, (m12[1] + m23[1]) * 0.5)
        mid = ((m012[0] + m123[0]) * 0.5, (m012[1] + m123[1]) * 0.5)
        rec(q0, m01, m012, mid, depth - 1)
        rec(mid, m123, m23, q3, depth - 1)

    rec(p0, p1, p2, p3, max_depth)
    return out


def warp_subpaths(
    subpaths: Iterable[Sequence[tuple[str, Sequence[Point]]]],
    src_rect: Rect,
    dest: Sequence[Point],
    *,
    flatness: float = 0.5,
) -> list[list[Point]]:
    """Warp vector subpaths (ops: 'M', 'L', 'Q', 'C') through homography and flatten to polylines."""
    H = homography_from_rect(src_rect, dest)
    polylines: list[list[Point]] = []
    for sp in subpaths:
        poly: list[Point] = []
        cur: Point | None = None
        for op, pts in sp:
            if op == 'M':
                cur = pts[0]
                poly.append(project_point(H, cur))
            elif op == 'L':
                cur = pts[0]
                poly.append(project_point(H, cur))
            elif op == 'Q':
                p0, q, p2 = pts[0], pts[1], pts[2]
                # Exact quadratic -> cubic degree elevation
                c1 = (p0[0] + (2.0 / 3.0) * (q[0] - p0[0]), p0[1] + (2.0 / 3.0) * (q[1] - p0[1]))
                c2 = (p2[0] + (2.0 / 3.0) * (q[0] - p2[0]), p2[1] + (2.0 / 3.0) * (q[1] - p2[1]))
                poly.extend(
                    flatten_cubic(
                        project_point(H, p0),
                        project_point(H, c1),
                        project_point(H, c2),
                        project_point(H, p2),
                        flatness=flatness,
                    )
                )
                cur = p2
            elif op == 'C':
                if cur is None:
                    raise ValueError('Cubic segment without starting point')
                c1, c2, p3 = pts[0], pts[1], pts[2]
                poly.extend(
                    flatten_cubic(
                        project_point(H, cur),
                        project_point(H, c1),
                        project_point(H, c2),
                        project_point(H, p3),
                        flatness=flatness,
                    )
                )
                cur = p3
            else:
                raise ValueError(f'Unsupported path op: {op!r}')
        if len(poly) >= 2 and math.hypot(poly[-1][0] - poly[0][0], poly[-1][1] - poly[0][1]) < 1e-6:
            poly.pop()
        if len(poly) >= 3:
            polylines.append(poly)
    return polylines
