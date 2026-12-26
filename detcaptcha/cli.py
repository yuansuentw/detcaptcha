"""Simple unified CLI shell for detcaptcha.

Supports:
- Overriding common generation parameters via flags or --config JSON
- Specifying output path (--out: directory for dataset, or .jpg/.png for single image)
- Specifying a font (.ttf/.otf) or cached glyph bank (.json) via --source / --font / --bank
- Auto-discovering a cached glyph bank (.json) or font (.ttf/.otf) in the current working directory when omitted
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import secrets
import sys
from typing import Any

from detcaptcha.font_export import DEFAULT_ALPHABET, SCHEMA_FONT_BANK, export_font
from detcaptcha.generator import (
    DEFAULT_CONFIG,
    MAX_WORKERS,
    _render_core,
    build_dataset,
    generate_batch,
    load_font_bank,
)


def _is_font_bank(path: Path) -> bool:
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
        return isinstance(data, dict) and data.get('schema') == SCHEMA_FONT_BANK
    except Exception:
        return False


def discover_source(cwd: Path) -> Path:
    """Search cwd for a cached detcaptcha JSON font bank first, then any .ttf/.otf font."""
    preferred = cwd / 'font-bank.json'
    if preferred.is_file() and _is_font_bank(preferred):
        return preferred
    for p in sorted(cwd.glob('*.json')):
        if p.is_file() and _is_font_bank(p):
            return p
    for ext in ('*.ttf', '*.TTF', '*.otf', '*.OTF'):
        hits = sorted(p for p in cwd.glob(ext) if p.is_file())
        if hits:
            return hits[0]
    raise FileNotFoundError(
        f'No detcaptcha font bank (.json) or font (.ttf/.otf) found in {cwd}; '
        'pass --source <path> or place a font/bank file in the working directory.'
    )


def resolve_bank(source: Path | None, cwd: Path, alphabet: str, save_bank: Path | None) -> tuple[dict, Path | None]:
    """Load a font bank dict from source (or auto-discovered in cwd); returns (bank, bank_path_if_on_disk)."""
    src = source if source is not None else discover_source(cwd)
    if not src.is_file():
        raise FileNotFoundError(f'Source file not found: {src}')
    suffix = src.suffix.lower()
    if suffix == '.json':
        bank, _ = load_font_bank(src)
        return bank, src
    if suffix in ('.ttf', '.otf'):
        bank = export_font(src, alphabet=alphabet)
        saved_path = None
        if save_bank is not None:
            data = (json.dumps(bank, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
            save_bank.parent.mkdir(parents=True, exist_ok=True)
            save_bank.write_bytes(data)
            saved_path = save_bank
        return bank, saved_path
    raise ValueError(f'Unsupported source file type: {src.suffix!r} (expected .json, .ttf, or .otf)')


def _build_config(args: argparse.Namespace) -> dict[str, Any]:
    cfg: dict[str, Any] = dict(DEFAULT_CONFIG)
    if args.config:
        extra = json.loads(args.config) if args.config.lstrip().startswith('{') else json.loads(Path(args.config).read_text(encoding='utf-8'))
        cfg.update(extra)
    overrides = {
        'width': args.width,
        'height': args.height,
        'text_length': args.text_length,
        'em_ratio': args.em_ratio,
        'warp_x_divisor': args.warp_x,
        'warp_y_divisor': args.warp_y,
        'flatness': args.flatness,
        'bg': args.bg,
        'fg': args.fg,
        'noise_calls': args.noise_calls,
        'noise_size_max': args.noise_size_max,
        'line_count': args.line_count,
        'line_points': args.line_points,
        'line_tension': args.line_tension,
        'line_width_px': args.line_width,
    }
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    if args.jpeg_quality is not None:
        cfg['jpeg_quality'] = None if args.jpeg_quality <= 0 else args.jpeg_quality
    return cfg


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog='detcaptcha',
        description='Generate deterministic synthetic CAPTCHA images or datasets.',
    )
    ap.add_argument('-s', '--source', '--font', '--bank', dest='source', type=Path, default=None,
                    help='Path to a .ttf/.otf font or cached .json font bank (default: auto-search current directory)')
    ap.add_argument('--save-bank', type=Path, default=None,
                    help='When --source is a .ttf/.otf font, also save the parsed JSON font bank to this path')
    ap.add_argument('--alphabet', default=DEFAULT_ALPHABET,
                    help='Alphabet used when exporting directly from a .ttf/.otf font')
    ap.add_argument('-o', '--out', type=Path, default=Path('generated'),
                    help='Output directory for batch/dataset images, or a .jpg/.png path for a single image (default: ./generated)')
    ap.add_argument('-n', '--count', type=int, default=16, help='Number of images to generate in batch/dataset mode (default: 16)')
    ap.add_argument('--prefix', default='', help='Filename prefix for batch mode (e.g. "cap_" -> cap_000001.jpg)')
    ap.add_argument('--suffix', default='', help='Filename suffix before extension for batch mode (e.g. "_v1" -> 000001_v1.jpg)')
    ap.add_argument('--dataset', action='store_true', help='Output full COCO/YOLO/mask dataset structure instead of flat batch images')
    ap.add_argument('--seed', type=int, default=None, help='Deterministic RNG seed (default: random each run)')
    ap.add_argument('--index', type=int, default=0, help='Sample index for single-image output (default: 0)')
    ap.add_argument('--text', default=None, help='Force exact text (single-image mode only)')
    ap.add_argument('--workers', type=int, default=1, help=f'Worker processes for --dataset mode (1..{MAX_WORKERS}, default: 1)')
    ap.add_argument('--no-masks', action='store_true', help='Skip per-character PNG masks in --dataset mode')
    ap.add_argument('--config', default=None, help='JSON string or path to override generator config')

    # Common generation parameter overrides
    ap.add_argument('--width', type=int, default=None)
    ap.add_argument('--height', type=int, default=None)
    ap.add_argument('--text-length', type=int, default=None)
    ap.add_argument('--em-ratio', type=float, default=None)
    ap.add_argument('--warp-x', type=float, default=None, help='Horizontal corner warp divisor (higher = less warp)')
    ap.add_argument('--warp-y', type=float, default=None, help='Vertical corner warp divisor (higher = less warp)')
    ap.add_argument('--flatness', type=float, default=None, help='Cubic Bezier flattening tolerance in px')
    ap.add_argument('--bg', type=int, default=None, help='Background gray level (0..255)')
    ap.add_argument('--fg', type=int, default=None, help='Foreground gray level (0..255)')
    ap.add_argument('--noise-calls', type=int, default=None)
    ap.add_argument('--noise-size-max', type=int, default=None)
    ap.add_argument('--line-count', type=int, default=None)
    ap.add_argument('--line-points', type=int, default=None)
    ap.add_argument('--line-tension', type=float, default=None)
    ap.add_argument('--line-width', type=float, default=None)
    ap.add_argument('--jpeg-quality', type=int, default=None, help='JPEG quality (0 disables JPEG and outputs PNG)')
    return ap


def main(argv: list[str] | None = None) -> None:
    ap = build_parser()
    args = ap.parse_args(argv)
    cwd = Path.cwd()
    try:
        cfg = _build_config(args)
        out = args.out
        single_file = out.suffix.lower() in ('.jpg', '.jpeg', '.png')
        if single_file and out.suffix.lower() == '.png' and args.jpeg_quality is None:
            cfg['jpeg_quality'] = None

        # If dataset mode needs a bank file on disk and source is a font without --save-bank, write a temp cache
        bank, bank_path = resolve_bank(args.source, cwd, args.alphabet, args.save_bank)
        seed = secrets.randbits(32) if args.seed is None else args.seed

        if single_file:
            img_bytes, _, _, params = _render_core(bank, args.index, seed, args.text, cfg)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(img_bytes)
            print(f'Wrote {out} ({len(img_bytes)} bytes, text={params["text"]}, seed={seed})')
            return

        if args.text is not None:
            ap.error('--text is only supported when --out is a single .jpg/.png file')

        if not args.dataset:
            written = generate_batch(out, bank, args.count, seed=seed, prefix=args.prefix, suffix=args.suffix, config=cfg)
            print(f'Generated {len(written)} images in {out} (seed={seed})')
            return

        # Dataset mode: build_dataset expects a JSON bank file path on disk
        if bank_path is None:
            import tempfile
            with tempfile.NamedTemporaryFile('wb', suffix='.json', delete=False) as tf:
                tf.write((json.dumps(bank, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8'))
                tmp_bank = Path(tf.name)
            try:
                manifest = build_dataset(out, tmp_bank, args.count, seed, workers=args.workers, config=cfg, masks=not args.no_masks)
            finally:
                tmp_bank.unlink(missing_ok=True)
        else:
            manifest = build_dataset(out, bank_path, args.count, seed, workers=args.workers, config=cfg, masks=not args.no_masks)
        print(f'Generated {manifest["count"]} dataset images in {out} (seed={seed})')
    except (OSError, ValueError) as exc:
        print(f'Error: {exc}', file=sys.stderr)
        sys.exit(2)


if __name__ == '__main__':
    main()
