"""Deterministic integer 4x supersampled software rasterizer, spline/noise drawing, and image encoding."""

from __future__ import annotations

import hashlib
import io
import math
import struct
import zlib
from typing import Sequence

import numpy as np
from PIL import Image

SS = 4  # 4x supersampling


class DeterministicRNG:
    """Platform-independent SplitMix64 PRNG seeded via SHA-256."""

    def __init__(self, *parts: object) -> None:
        digest = hashlib.sha256('|'.join(str(p) for p in parts).encode('utf-8')).digest()
        self.state = int.from_bytes(digest[:8], 'little')

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    def randrange(self, start: int, stop: int) -> int:
        span = stop - start
        if span <= 0:
            return start
        return start + (self.next_u64() % span)

    def choice(self, seq: Sequence):
        return seq[self.randrange(0, len(seq))]


def rasterize_evenodd(polylines: Sequence[Sequence[tuple[float, float]]], w: int, h: int) -> np.ndarray:
    """Rasterize closed polylines into a (h*SS, w*SS) uint8 mask using scanline even-odd fill."""
    w4, h4 = w * SS, h * SS
    mask = np.zeros((h4, w4), dtype=np.uint8)
    edges: list[tuple[float, float, float, float]] = []
    for poly in polylines:
        n = len(poly)
        if n < 3:
            continue
        for i in range(n):
            x0, y0 = poly[i]
            x1, y1 = poly[(i + 1) % n]
            x0 *= SS; y0 *= SS; x1 *= SS; y1 *= SS
            if y0 == y1:
                continue
            if y0 > y1:
                x0, y0, x1, y1 = x1, y1, x0, y0
            edges.append((y0, y1, x0, (x1 - x0) / (y1 - y0)))
    if not edges:
        return mask
    y_min = max(0, int(math.floor(min(e[0] for e in edges))))
    y_max = min(h4 - 1, int(math.ceil(max(e[1] for e in edges))))
    for y in range(y_min, y_max + 1):
        yc = y + 0.5
        xs = [x0 + (yc - y0) * inv_m for y0, y1, x0, inv_m in edges if y0 <= yc < y1]
        if len(xs) < 2:
            continue
        xs.sort()
        row = mask[y]
        for k in range(0, len(xs) - 1, 2):
            a = max(0, int(math.ceil(xs[k] - 0.5)))
            b = min(w4, int(math.floor(xs[k + 1] - 0.5)) + 1)
            if a < b:
                row[a:b] = 1
    return mask


def draw_ellipse(mask: np.ndarray, cx: float, cy: float, rx: float, ry: float) -> None:
    """Fill an axis-aligned ellipse on a 4x supersampled mask."""
    if rx <= 0 or ry <= 0:
        return
    h4, w4 = mask.shape
    x0 = max(0, int(math.floor(cx - rx)))
    x1 = min(w4 - 1, int(math.ceil(cx + rx)))
    y0 = max(0, int(math.floor(cy - ry)))
    y1 = min(h4 - 1, int(math.ceil(cy + ry)))
    if x0 > x1 or y0 > y1:
        return
    yy, xx = np.ogrid[y0:y1 + 1, x0:x1 + 1]
    inside = ((xx + 0.5 - cx) / rx) ** 2 + ((yy + 0.5 - cy) / ry) ** 2 <= 1.0
    mask[y0:y1 + 1, x0:x1 + 1] |= inside.astype(np.uint8)


def cardinal_spline_points(
    pts: Sequence[tuple[float, float]],
    tension: float = 0.5,
    samples_per_seg: int = 32,
) -> list[tuple[float, float]]:
    """Evaluate an open Cardinal spline through control points pts with given tension."""
    n = len(pts)
    if n < 2:
        return list(pts)
    out: list[tuple[float, float]] = []
    for i in range(n - 1):
        p0 = pts[max(0, i - 1)]
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[min(n - 1, i + 2)]
        # Tangent vectors: t_i = tension * (p_{i+1} - p_{i-1})
        m1x = tension * (p2[0] - p0[0])
        m1y = tension * (p2[1] - p0[1])
        m2x = tension * (p3[0] - p1[0])
        m2y = tension * (p3[1] - p1[1])
        for s in range(samples_per_seg + (1 if i == n - 2 else 0)):
            t = s / samples_per_seg
            t2 = t * t
            t3 = t2 * t
            h00 = 2 * t3 - 3 * t2 + 1
            h10 = t3 - 2 * t2 + t
            h01 = -2 * t3 + 3 * t2
            h11 = t3 - t2
            x = h00 * p1[0] + h10 * m1x + h01 * p2[0] + h11 * m2x
            y = h00 * p1[1] + h10 * m1y + h01 * p2[1] + h11 * m2y
            out.append((x, y))
    return out


def draw_polyline(mask: np.ndarray, pts: Sequence[tuple[float, float]], width_px: float) -> None:
    """Sweep a circular brush of diameter width_px along polyline pts on a 4x supersampled mask."""
    if len(pts) < 2 or width_px <= 0:
        return
    r = width_px * SS * 0.5
    h4, w4 = mask.shape
    for i in range(len(pts) - 1):
        x0, y0 = pts[i][0] * SS, pts[i][1] * SS
        x1, y1 = pts[i + 1][0] * SS, pts[i + 1][1] * SS
        steps = max(1, int(math.ceil(math.hypot(x1 - x0, y1 - y0))))
        for s in range(steps + 1):
            t = s / steps
            cx = x0 + (x1 - x0) * t
            cy = y0 + (y1 - y0) * t
            if -r <= cx < w4 + r and -r <= cy < h4 + r:
                draw_ellipse(mask, cx, cy, r, r)


def downsample_coverage(mask_hi: np.ndarray) -> np.ndarray:
    """Box-filter (h*SS, w*SS) binary mask to (h, w) coverage in [0, 16]."""
    h4, w4 = mask_hi.shape
    return mask_hi.reshape(h4 // SS, SS, w4 // SS, SS).sum(axis=(1, 3), dtype=np.int32)


def encode_jpeg(gray: np.ndarray, quality: int = 75, subsampling: int = 2) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(gray, mode='L').convert('RGB').save(buf, format='JPEG', quality=quality, subsampling=subsampling)
    return buf.getvalue()


def decode_jpeg(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as im:
        return np.asarray(im.convert('L'), dtype=np.uint8)


def encode_png(gray: np.ndarray) -> bytes:
    h, w = gray.shape
    raw = b''.join(b'\x00' + gray[y].tobytes() for y in range(h))

    def chunk(tag: bytes, body: bytes) -> bytes:
        return struct.pack('>I', len(body)) + tag + body + struct.pack('>I', zlib.crc32(tag + body) & 0xFFFFFFFF)

    return (
        b'\x89PNG\r\n\x1a\n'
        + chunk(b'IHDR', struct.pack('>IIBBBBB', w, h, 8, 0, 0, 0, 0))
        + chunk(b'IDAT', zlib.compress(raw, 6))
        + chunk(b'IEND', b'')
    )
