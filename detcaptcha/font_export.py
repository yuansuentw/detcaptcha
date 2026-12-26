"""Export glyph vector outlines from any local TrueType/OpenType (.ttf/.otf) font into a portable JSON bank.

No font binaries or copyrighted glyph outlines are bundled with this package.
Run this exporter locally with any font you are licensed to use (e.g., an SIL OFL font such as Liberation Sans).
Requires `fonttools` (`pip install 'detcaptcha[fonts]'`).
"""

from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

DEFAULT_ALPHABET = '2346789ACDEFGHJKLNPQRTUVXYZ'
SCHEMA_FONT_BANK = 'detcaptcha-font-bank-v1'


def export_font(font_path: Path, alphabet: str = DEFAULT_ALPHABET) -> dict:
    """Parse a local .ttf/.otf font and return a JSON-serializable glyph outline bank."""
    from fontTools.pens.basePen import BasePen
    from fontTools.ttLib import TTFont

    class _OutlinePen(BasePen):
        def __init__(self, glyph_set):
            super().__init__(glyph_set)
            self.subpaths: list[list[list]] = []
            self.cur: list[list] | None = None

        def _moveTo(self, p):
            self.cur = [['M', [[float(p[0]), float(p[1])]]]]

        def _lineTo(self, p):
            assert self.cur is not None
            self.cur.append(['L', [[float(p[0]), float(p[1])]]])

        def _qCurveToOne(self, q, p2):
            assert self.cur is not None
            p0 = self._getCurrentPoint()
            self.cur.append(['Q', [[float(p0[0]), float(p0[1])], [float(q[0]), float(q[1])], [float(p2[0]), float(p2[1])]]])

        def _curveToOne(self, c1, c2, p3):
            assert self.cur is not None
            self.cur.append(['C', [[float(c1[0]), float(c1[1])], [float(c2[0]), float(c2[1])], [float(p3[0]), float(p3[1])]]])

        def _closePath(self):
            if self.cur:
                self.subpaths.append(self.cur)
            self.cur = None

        _endPath = _closePath

    font_bytes = font_path.read_bytes()
    with TTFont(BytesIO(font_bytes)) as tt:
        names = tt['name']
        family = names.getBestFamilyName() or font_path.stem
        subfamily = names.getBestSubFamilyName() or 'Regular'
        glyph_set = tt.getGlyphSet()
        cmap = tt.getBestCmap() or {}
        upm = int(tt['head'].unitsPerEm)
        os2 = tt['OS/2'] if 'OS/2' in tt else None
        ascent = int(os2.usWinAscent) if os2 is not None else int(tt['hhea'].ascent)

        glyphs: dict[str, dict] = {}
        for ch in alphabet:
            glyph_name = cmap.get(ord(ch))
            if glyph_name is None:
                raise ValueError(f'Font {font_path} does not contain character {ch!r}')
            glyph = glyph_set[glyph_name]
            pen = _OutlinePen(glyph_set)
            glyph.draw(pen)
            if not pen.subpaths:
                raise ValueError(f'Empty outline for character {ch!r} in {font_path}')
            glyphs[ch] = {'advance': float(glyph.width), 'subpaths': pen.subpaths}

    return {
        'schema': SCHEMA_FONT_BANK,
        'alphabet': alphabet,
        'font': {
            'family': family,
            'subfamily': subfamily,
            'sourceFile': font_path.name,
            'sourceSHA256': sha256(font_bytes).hexdigest(),
            'unitsPerEm': upm,
            'ascent': ascent,
            'glyphs': glyphs,
        },
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('font', type=Path, help='Path to a local .ttf or .otf font file')
    ap.add_argument('--out', type=Path, required=True, help='Output JSON glyph bank path')
    ap.add_argument('--alphabet', default=DEFAULT_ALPHABET, help=f'Characters to export (default: {DEFAULT_ALPHABET})')
    args = ap.parse_args(argv)
    bank = export_font(args.font, args.alphabet)
    data = (json.dumps(bank, sort_keys=True, separators=(',', ':')) + '\n').encode('utf-8')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    meta = bank['font']
    print(f'{args.out}: {meta["family"]} {meta["subfamily"]} ({len(args.alphabet)} glyphs), SHA-256 {sha256(data).hexdigest()}')


if __name__ == '__main__':
    main()
