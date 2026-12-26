"""Deterministic synthetic CAPTCHA generator using clean-room projective warp and 4x supersampled rasterization."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
import os
import pathlib
import platform
import secrets
import sys
import time
from typing import Any

import numpy as np

from detcaptcha.font_export import DEFAULT_ALPHABET, SCHEMA_FONT_BANK
from detcaptcha.perspective import warp_subpaths
from detcaptcha.raster import (
    SS,
    DeterministicRNG,
    cardinal_spline_points,
    decode_jpeg,
    downsample_coverage,
    draw_ellipse,
    draw_polyline,
    encode_jpeg,
    encode_png,
    rasterize_evenodd,
)

SCHEMA_MANIFEST = 'detcaptcha-dataset-v1'
MAX_WORKERS = 4
THREAD_ENV = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')

DEFAULT_CONFIG: dict[str, Any] = {
    'width': 200,
    'height': 60,
    'text_length': 5,
    'em_ratio': 0.8,              # font em size = int(height * em_ratio)
    'lead_em': 1.0 / 6.0,         # left padding inside each character cell (in em)
    'warp_x_divisor': 6.0,        # corner horizontal inset range: cell_w / warp_x_divisor
    'warp_y_divisor': 6.0,        # corner vertical inset range: cell_h / warp_y_divisor
    'px_offset': 0.5,             # pixel-center coordinate offset (px)
    'flatness': 0.5,              # cubic Bezier de Casteljau flatness threshold (px)
    'bg': 76,
    'fg': 255,
    'noise_calls': 400,           # number of random ellipse noise draws
    'noise_size_max': 5,          # ellipse width/height sampled in [0, noise_size_max)
    'line_count': 1,
    'line_points': 4,
    'line_tension': 1.75,
    'line_width_px': 1.92,
    'jpeg_quality': 75,           # None to disable JPEG compression
    'jpeg_subsampling': 2,        # 4:2:0
}


def generate_text(
    length: int = 5,
    alphabet: str = DEFAULT_ALPHABET,
    *,
    seed: int | None = None,
    index: int = 0,
    rng: DeterministicRNG | None = None,
) -> str:
    """Generate a random CAPTCHA string using the default 27-char alphabet (or a custom alphabet).

    If `rng` or `seed` is provided, output is deterministic; otherwise uses OS cryptographic randomness.
    """
    if length < 1:
        raise ValueError(f'length must be >= 1, got {length}')
    if not alphabet:
        raise ValueError('alphabet must be non-empty')
    if rng is not None:
        return ''.join(rng.choice(alphabet) for _ in range(length))
    if seed is not None:
        r = DeterministicRNG('detcaptcha', seed, index)
        return ''.join(r.choice(alphabet) for _ in range(length))
    return ''.join(secrets.choice(alphabet) for _ in range(length))


def load_font_bank(path: str | pathlib.Path) -> tuple[dict, str]:
    p = pathlib.Path(path)
    data = p.read_bytes()
    bank = json.loads(data.decode('utf-8'))
    if bank.get('schema') != SCHEMA_FONT_BANK:
        raise ValueError(f'{p} is not a valid {SCHEMA_FONT_BANK} file')
    return bank, hashlib.sha256(data).hexdigest()


def _scale_glyph_subpaths(
    subpaths: list,
    em: float,
    upm: float,
    ascent: float,
    cell: tuple[float, float, float, float],
    lead_em: float,
) -> list[list[tuple[str, list[tuple[float, float]]]]]:
    k = em / upm
    ox = cell[0] + lead_em * em
    oy = cell[1] + ascent * k

    def T(pt: list[float]) -> tuple[float, float]:
        return (ox + pt[0] * k, oy - pt[1] * k)

    out = []
    for sp in subpaths:
        out.append([(op, [T(p) for p in pts]) for op, pts in sp])
    return out


def _sample_quad(
    rng: DeterministicRNG,
    cell: tuple[float, float, float, float],
    w: int,
    h: int,
    x_div: float,
    y_div: float,
) -> list[tuple[float, float]]:
    cx, cy, cw, ch = cell
    dx = max(1, int(cw / x_div))
    dy = max(1, int(ch / y_div))
    tl = (float(max(0, min(w - 1, int(cx) + rng.randrange(0, dx)))),
          float(max(0, min(h - 1, int(cy) + rng.randrange(0, dy)))))
    tr = (float(max(0, min(w - 1, int(cx + cw) - rng.randrange(0, dx)))),
          float(max(0, min(h - 1, int(cy) + rng.randrange(0, dy)))))
    bl = (float(max(0, min(w - 1, int(cx) + rng.randrange(0, dx)))),
          float(max(0, min(h - 1, int(cy + ch) - rng.randrange(0, dy)))))
    br = (float(max(0, min(w - 1, int(cx + cw) - rng.randrange(0, dx)))),
          float(max(0, min(h - 1, int(cy + ch) - rng.randrange(0, dy)))))
    return [tl, tr, bl, br]


def generate(
    bank: dict,
    index: int,
    seed: int,
    *,
    forced_text: str | None = None,
    config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    """Render one deterministic synthetic CAPTCHA. Returns (gray_u8[H, W], chars, params)."""
    img_bytes, gray, chars, params = _render_core(bank, index, seed, forced_text, config)
    return gray, chars, params


def _render_core(
    bank: dict,
    index: int,
    seed: int,
    forced_text: str | None,
    config: dict[str, Any] | None,
) -> tuple[bytes, np.ndarray, list[dict[str, Any]], dict[str, Any]]:
    cfg = dict(DEFAULT_CONFIG)
    if config:
        cfg.update(config)

    w, h = int(cfg['width']), int(cfg['height'])
    n_chars = int(cfg['text_length'])
    alphabet: str = bank['alphabet']
    font = bank['font']
    upm = float(font['unitsPerEm'])
    ascent = float(font['ascent'])
    em = float(int(h * float(cfg['em_ratio'])))

    rng = DeterministicRNG('detcaptcha', seed, index)
    if forced_text is not None:
        if len(forced_text) != n_chars or any(c not in alphabet for c in forced_text):
            raise ValueError(f'forced_text must be {n_chars} chars from alphabet')
        text = forced_text
    else:
        text = generate_text(n_chars, alphabet, rng=rng)

    cell_w = w / n_chars
    glyph_cov = np.zeros((h, w), dtype=np.int32)
    chars: list[dict[str, Any]] = []

    for i, ch in enumerate(text):
        cell = (i * cell_w, 0.0, cell_w, float(h))
        g_entry = font['glyphs'][ch]
        scaled = _scale_glyph_subpaths(g_entry['subpaths'], em, upm, ascent, cell, float(cfg['lead_em']))
        crng = DeterministicRNG('detcaptcha-quad', seed, index, i)
        dest = _sample_quad(crng, cell, w, h, float(cfg['warp_x_divisor']), float(cfg['warp_y_divisor']))
        polylines = warp_subpaths(scaled, cell, dest, flatness=float(cfg['flatness']))
        off = float(cfg.get('px_offset', 0.5))
        if off:
            polylines = [[(x + off, y + off) for x, y in poly] for poly in polylines]
        mask_hi = rasterize_evenodd(polylines, w, h)
        cov = downsample_coverage(mask_hi)
        ys, xs = np.nonzero(cov)
        if len(xs) < 10:
            raise ValueError(f'Insufficient raster support for char {ch!r} at slot {i}')
        box = [int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)]
        mask_u8 = ((cov * 255 + 8) // 16).astype(np.uint8)
        chars.append({
            'char': ch,
            'class_id': alphabet.index(ch),
            'bbox': box,
            'area': int(len(xs)),
            'mask': mask_u8,
            'warpDest': [[int(p[0]), int(p[1])] for p in dest],
        })
        glyph_cov = np.maximum(glyph_cov, cov)

    # Clutter: ellipses + cardinal spline lines on 4x mask
    clutter_hi = np.zeros((h * SS, w * SS), dtype=np.uint8)
    max_sz = int(cfg['noise_size_max'])
    for _ in range(int(cfg['noise_calls'])):
        nx = rng.randrange(0, w)
        ny = rng.randrange(0, h)
        nw = rng.randrange(0, max_sz)
        nh = rng.randrange(0, max_sz)
        if nw > 0 and nh > 0:
            draw_ellipse(clutter_hi, (nx + nw * 0.5) * SS, (ny + nh * 0.5) * SS, nw * SS * 0.5, nh * SS * 0.5)

    for _ in range(int(cfg['line_count'])):
        ctrl = [(float(rng.randrange(0, w)), float(rng.randrange(0, h))) for _ in range(int(cfg['line_points']))]
        curve = cardinal_spline_points(ctrl, tension=float(cfg['line_tension']))
        draw_polyline(clutter_hi, curve, float(cfg['line_width_px']))

    bright = np.maximum(glyph_cov, downsample_coverage(clutter_hi))
    bg, fg = int(cfg['bg']), int(cfg['fg'])
    raw_gray = (bg + ((fg - bg) * bright + 8) // 16).astype(np.uint8)

    if cfg.get('jpeg_quality'):
        img_bytes = encode_jpeg(raw_gray, int(cfg['jpeg_quality']), int(cfg.get('jpeg_subsampling', 2)))
        final_gray = decode_jpeg(img_bytes)
    else:
        img_bytes = encode_png(raw_gray)
        final_gray = raw_gray

    params = {
        'text': text,
        'width': w,
        'height': h,
        'fontSize': em,
        'background': bg,
        'foreground': fg,
        'jpegQuality': cfg.get('jpeg_quality'),
    }
    return img_bytes, final_gray, chars, params


def generate_batch(
    out: str | pathlib.Path,
    bank: dict,
    count: int,
    *,
    seed: int | None = None,
    prefix: str = '',
    suffix: str = '',
    config: dict[str, Any] | None = None,
) -> list[tuple[pathlib.Path, str]]:
    """Render `count` images directly into `out` as `{prefix}{seq:06d}{suffix}.{ext}` (1-based sequence)."""
    if count < 1:
        raise ValueError(f'count must be >= 1, got {count}')
    out_dir = pathlib.Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    effective_seed = secrets.randbits(32) if seed is None else seed
    written: list[tuple[pathlib.Path, str]] = []
    for i in range(count):
        img_bytes, _, _, params = _render_core(bank, i, effective_seed, None, config)
        ext = 'jpg' if params['jpegQuality'] else 'png'
        file_path = out_dir / f'{prefix}{i + 1:06d}{suffix}.{ext}'
        file_path.write_bytes(img_bytes)
        written.append((file_path, params['text']))
    return written


def _json_bytes(obj: Any) -> bytes:
    return (json.dumps(obj, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')


def render_item(bank: dict, index: int, seed: int, config: dict[str, Any] | None = None, masks: bool = True) -> dict:
    img_bytes, gray, chars, params = _render_core(bank, index, seed, None, config)
    w, h = params['width'], params['height']
    name = f'{index:06d}'
    split = 'val' if index % 5 == 0 else 'train'
    ext = 'jpg' if params['jpegQuality'] else 'png'
    impath = f'images/{split}/{name}.{ext}'
    labels, annotations, mask_files = [], [], []
    for pos, ch in enumerate(chars):
        x, y, bw, bh = ch['bbox']
        labels.append(f'{ch["class_id"]} {(x + bw / 2) / w:.6f} {(y + bh / 2) / h:.6f} {bw / w:.6f} {bh / h:.6f}')
        m_u8 = ch.pop('mask')
        ann: dict[str, Any] = {'category_id': ch['class_id'] + 1, 'bbox': ch['bbox'], 'area': ch['area'], 'iscrowd': 0, 'position': pos}
        if masks:
            mname = f'masks/{name}_{pos}.png'
            mask_files.append((mname, encode_png(m_u8)))
            ann['mask_file'] = mname
        annotations.append(ann)
    label_bytes = ('\n'.join(labels) + '\n').encode('utf-8')
    return {
        'index': index, 'name': name, 'split': split, 'image': impath,
        'image_bytes': img_bytes, 'label': label_bytes,
        'params': _json_bytes({'settings': params, 'characters': chars}),
        'masks': mask_files, 'annotations': annotations, 'text': params['text'],
        'width': w, 'height': h,
        'imageSHA256': hashlib.sha256(img_bytes).hexdigest(),
        'rawPixelSHA256': hashlib.sha256(gray.tobytes()).hexdigest(),
        'labelSHA256': hashlib.sha256(label_bytes).hexdigest(),
    }


_JOB: dict[str, Any] = {}


def _init_worker(bank_bytes: bytes, seed: int, config: dict | None, masks: bool) -> None:
    for key in THREAD_ENV:
        os.environ[key] = '1'
    _JOB.update(bank=json.loads(bank_bytes), seed=seed, config=config, masks=masks)


def _render_job(index: int) -> dict:
    return render_item(_JOB['bank'], index, _JOB['seed'], _JOB['config'], _JOB['masks'])


def build_dataset(
    out: str | pathlib.Path,
    bank_path: str | pathlib.Path,
    count: int,
    seed: int = 2026,
    *,
    workers: int = 1,
    config: dict[str, Any] | None = None,
    masks: bool = True,
) -> dict:
    if not 1 <= workers <= MAX_WORKERS:
        raise ValueError(f'workers must be in 1..{MAX_WORKERS}')
    out_dir = pathlib.Path(out)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise ValueError('Output directory must be new or empty')
    bank_p = pathlib.Path(bank_path)
    bank_bytes = bank_p.read_bytes()
    bank, bank_sha = load_font_bank(bank_p)
    alphabet = bank['alphabet']
    effective = dict(DEFAULT_CONFIG)
    if config:
        effective.update(config)

    started = time.time()
    for sub in ['images/train', 'images/val', 'labels/train', 'labels/val', 'params'] + (['masks'] if masks else []):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)

    coco = {'images': [], 'annotations': [], 'categories': [{'id': i + 1, 'name': ch} for i, ch in enumerate(alphabet)]}
    manifest = {
        'schema': SCHEMA_MANIFEST, 'seed': seed, 'count': count,
        'bankSHA256': bank_sha, 'classOrder': list(alphabet), 'config': effective,
        'masks': masks, 'files': [],
    }

    saved = {k: os.environ.get(k) for k in THREAD_ENV}
    for k in THREAD_ENV:
        os.environ[k] = '1'
    try:
        pool = multiprocessing.get_context('spawn').Pool(
            processes=workers, initializer=_init_worker, initargs=(bank_bytes, seed, config, masks),
        )
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    ann_id = 1
    with pool:
        for rec in pool.imap(_render_job, range(count), chunksize=4):
            (out_dir / rec['image']).write_bytes(rec['image_bytes'])
            (out_dir / f'labels/{rec["split"]}/{rec["name"]}.txt').write_bytes(rec['label'])
            (out_dir / f'params/{rec["name"]}.json').write_bytes(rec['params'])
            for mname, mdata in rec['masks']:
                (out_dir / mname).write_bytes(mdata)
            coco['images'].append({'id': rec['index'] + 1, 'file_name': rec['image'], 'width': rec['width'], 'height': rec['height'], 'text': rec['text']})
            for ann in rec['annotations']:
                ann.update({'id': ann_id, 'image_id': rec['index'] + 1})
                coco['annotations'].append(ann)
                ann_id += 1
            manifest['files'].append({
                'image': rec['image'], 'imageSHA256': rec['imageSHA256'],
                'rawPixelSHA256': rec['rawPixelSHA256'], 'labelSHA256': rec['labelSHA256'], 'text': rec['text'],
            })

    (out_dir / 'coco.json').write_bytes(_json_bytes(coco))
    (out_dir / 'manifest.json').write_bytes(_json_bytes(manifest))
    (out_dir / 'classes.json').write_bytes(_json_bytes(list(alphabet)))
    yaml_txt = 'path: .\ntrain: images/train\nval: images/val\nnames:\n' + ''.join(f'  {i}: "{ch}"\n' for i, ch in enumerate(alphabet))
    (out_dir / 'dataset.yaml').write_bytes(yaml_txt.encode('utf-8'))
    run_info = {'workers': workers, 'elapsedSeconds': round(time.time() - started, 2), 'python': platform.python_version()}
    (out_dir / 'run_info.json').write_bytes(_json_bytes(run_info))
    return manifest


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--bank', required=True, help='Path to JSON font bank generated by detcaptcha-build-font')
    ap.add_argument('--out', default='generated', help='Output directory (must be new or empty)')
    ap.add_argument('--count', type=int, default=16)
    ap.add_argument('--seed', type=int, default=2026)
    ap.add_argument('--workers', type=int, default=1)
    ap.add_argument('--config', help='JSON string or file path overriding DEFAULT_CONFIG')
    ap.add_argument('--no-masks', action='store_true')
    args = ap.parse_args(argv)
    cfg = None
    if args.config:
        cfg = json.loads(args.config) if args.config.lstrip().startswith('{') else json.loads(pathlib.Path(args.config).read_text())
    build_dataset(args.out, args.bank, args.count, args.seed, workers=args.workers, config=cfg, masks=not args.no_masks)


if __name__ == '__main__':
    main()
