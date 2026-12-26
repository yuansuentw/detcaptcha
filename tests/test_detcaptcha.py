"""Unit tests for detcaptcha (clean-room perspective warp, Bezier flattening, font export, and deterministic rendering)."""

import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from detcaptcha import (
    DEFAULT_ALPHABET,
    SCHEMA_FONT_BANK,
    build_dataset,
    export_font,
    flatten_cubic,
    generate,
    generate_batch,
    generate_text,
    homography_from_rect,
    load_font_bank,
    project_point,
    warp_subpaths,
)


def _dummy_bank() -> dict:
    """Self-contained synthetic rectangle/curved glyph bank so tests run without any system fonts."""
    alphabet = 'ABCDE'
    rect_sp = [[
        ['M', [[100.0, 0.0]]],
        ['L', [[600.0, 0.0]]],
        ['L', [[600.0, 700.0]]],
        ['Q', [[600.0, 700.0], [350.0, 820.0], [100.0, 700.0]]],
    ]]
    glyphs = {ch: {'advance': 700.0, 'subpaths': rect_sp} for ch in alphabet}
    return {
        'schema': SCHEMA_FONT_BANK,
        'alphabet': alphabet,
        'font': {
            'family': 'SyntheticTest',
            'subfamily': 'Regular',
            'sourceFile': 'synthetic.ttf',
            'sourceSHA256': '0' * 64,
            'unitsPerEm': 1000,
            'ascent': 800,
            'glyphs': glyphs,
        },
    }


def _tree_hashes(root: Path, skip=('run_info.json',)) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob('*'))
        if p.is_file() and p.name not in skip
    }


class PerspectiveTests(unittest.TestCase):
    def test_homography_maps_four_corners_exactly(self):
        rect = (40.0, 0.0, 40.0, 60.0)
        dest = [(43.0, 5.0), (77.0, 2.0), (41.0, 55.0), (79.0, 58.0)]
        H = homography_from_rect(rect, dest)
        src_corners = [(40.0, 0.0), (80.0, 0.0), (40.0, 60.0), (80.0, 60.0)]
        for sc, dc in zip(src_corners, dest):
            px, py = project_point(H, sc)
            self.assertAlmostEqual(px, dc[0], places=6)
            self.assertAlmostEqual(py, dc[1], places=6)

    def test_flatten_cubic_stays_on_curve(self):
        p0, p1, p2, p3 = (0.0, 0.0), (10.0, 30.0), (30.0, -10.0), (40.0, 20.0)
        pts = flatten_cubic(p0, p1, p2, p3, flatness=0.25)
        self.assertGreater(len(pts), 2)
        self.assertEqual(pts[-1], p3)
        # Every returned point must lie within bounding box of control points (convex hull property)
        for x, y in pts:
            self.assertTrue(0.0 <= x <= 40.0 and -10.0 <= y <= 30.0)

    def test_warp_subpaths_returns_closed_polyline(self):
        rect = (0.0, 0.0, 40.0, 60.0)
        dest = [(2.0, 3.0), (38.0, 1.0), (1.0, 58.0), (39.0, 59.0)]
        sp = [[('M', [(5.0, 5.0)]), ('L', [(35.0, 5.0)]), ('L', [(35.0, 55.0)]), ('L', [(5.0, 55.0)])]]
        polys = warp_subpaths(sp, rect, dest, flatness=0.5)
        self.assertEqual(len(polys), 1)
        self.assertEqual(len(polys[0]), 4)


class GeneratorTests(unittest.TestCase):
    def test_defaults_match_v10_parameters(self):
        from detcaptcha import DEFAULT_CONFIG
        self.assertEqual((DEFAULT_CONFIG['width'], DEFAULT_CONFIG['height'], DEFAULT_CONFIG['text_length']), (200, 60, 5))
        self.assertAlmostEqual(DEFAULT_CONFIG['em_ratio'], 0.8)
        self.assertAlmostEqual(DEFAULT_CONFIG['lead_em'], 1.0 / 6.0)
        self.assertEqual((DEFAULT_CONFIG['warp_x_divisor'], DEFAULT_CONFIG['warp_y_divisor']), (6.0, 6.0))
        self.assertAlmostEqual(DEFAULT_CONFIG['px_offset'], 0.5)
        self.assertEqual((DEFAULT_CONFIG['bg'], DEFAULT_CONFIG['fg']), (76, 255))
        self.assertEqual((DEFAULT_CONFIG['noise_calls'], DEFAULT_CONFIG['noise_size_max']), (400, 5))
        self.assertEqual((DEFAULT_CONFIG['line_count'], DEFAULT_CONFIG['line_points']), (1, 4))
        self.assertAlmostEqual(DEFAULT_CONFIG['line_tension'], 1.75)
        self.assertAlmostEqual(DEFAULT_CONFIG['line_width_px'], 1.92)
        self.assertEqual((DEFAULT_CONFIG['jpeg_quality'], DEFAULT_CONFIG['jpeg_subsampling']), (75, 2))

    def test_generate_text_default_alphabet_and_determinism(self):
        t_rand = generate_text()
        self.assertEqual(len(t_rand), 5)
        self.assertTrue(all(c in DEFAULT_ALPHABET for c in t_rand))
        self.assertEqual(generate_text(6, seed=42, index=3), generate_text(6, seed=42, index=3))
        self.assertNotEqual(generate_text(6, seed=42, index=3), generate_text(6, seed=42, index=4))

    def test_deterministic_generate_and_forced_text(self):
        bank = _dummy_bank()
        g1, c1, p1 = generate(bank, 0, 1234, forced_text='ABCDE')
        g2, c2, p2 = generate(bank, 0, 1234, forced_text='ABCDE')
        self.assertEqual(g1.shape, (60, 200))
        self.assertEqual(g1.dtype, np.uint8)
        self.assertTrue(np.array_equal(g1, g2))
        self.assertEqual(p1, p2)
        self.assertEqual([c['char'] for c in c1], list('ABCDE'))
        self.assertEqual(len(c1), 5)

    def test_build_dataset_worker_invariance(self):
        bank = _dummy_bank()
        with tempfile.TemporaryDirectory() as tmp:
            bank_path = Path(tmp) / 'bank.json'
            bank_path.write_text(json.dumps(bank))
            loaded, sha_b = load_font_bank(bank_path)
            self.assertEqual(loaded['schema'], SCHEMA_FONT_BANK)
            self.assertEqual(len(sha_b), 64)

            d1 = Path(tmp) / 'w1'
            d2 = Path(tmp) / 'w2'
            build_dataset(d1, bank_path, count=8, seed=99, workers=1)
            build_dataset(d2, bank_path, count=8, seed=99, workers=2)
            self.assertEqual(_tree_hashes(d1), _tree_hashes(d2))

    def test_font_export_on_system_font_if_available(self):
        try:
            import fontTools  # noqa: F401
        except ImportError:
            self.skipTest('fonttools not installed')
        candidates = [
            Path('/System/Library/Fonts/Supplemental/Arial.ttf'),
            Path('/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf'),
        ]
        font_file = next((p for p in candidates if p.is_file()), None)
        if font_file is None:
            self.skipTest('No test system font available')
        bank = export_font(font_file, alphabet='ABC12')
        self.assertEqual(bank['schema'], SCHEMA_FONT_BANK)
        self.assertEqual(set(bank['font']['glyphs'].keys()), set('ABC12'))
        gray, chars, _ = generate(bank, 0, 42, forced_text='ABC12')
        self.assertEqual(gray.shape, (60, 200))
        self.assertEqual(len(chars), 5)


class CLITests(unittest.TestCase):
    def test_auto_discovers_bank_in_cwd_and_renders_single_and_dataset(self):
        import contextlib
        import io
        import os
        from detcaptcha.cli import main as cli_main

        bank = _dummy_bank()
        with tempfile.TemporaryDirectory() as tmp:
            cwd = Path(tmp)
            (cwd / 'font-bank.json').write_text(json.dumps(bank))
            old_cwd = Path.cwd()
            try:
                os.chdir(cwd)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    cli_main(['--out', 'one.png', '--text', 'ABCDE', '--bg', '40', '--line-count', '2', '--noise-calls', '50'])
                out_img = cwd / 'one.png'
                self.assertTrue(out_img.is_file())
                self.assertEqual(out_img.read_bytes()[:8], b'\x89PNG\r\n\x1a\n')

                # Flat batch mode (default): sequential numbering with optional prefix/suffix
                with contextlib.redirect_stdout(io.StringIO()):
                    cli_main(['--out', 'batch_default', '--count', '3', '--seed', '7'])
                self.assertEqual(sorted(p.name for p in (cwd / 'batch_default').iterdir()),
                                 ['000001.jpg', '000002.jpg', '000003.jpg'])

                with contextlib.redirect_stdout(io.StringIO()):
                    cli_main(['--out', 'batch_affix', '--count', '2', '--prefix', 'cap_', '--suffix', '_ok', '--jpeg-quality', '0'])
                self.assertEqual(sorted(p.name for p in (cwd / 'batch_affix').iterdir()),
                                 ['cap_000001_ok.png', 'cap_000002_ok.png'])

                # Dataset mode (--dataset): COCO/YOLO/manifest
                with contextlib.redirect_stdout(io.StringIO()):
                    cli_main(['--out', 'ds', '--dataset', '--count', '4', '--seed', '7', '--no-masks', '--jpeg-quality', '80'])
                manifest = json.loads((cwd / 'ds' / 'manifest.json').read_text())
                self.assertEqual(manifest['count'], 4)
                self.assertEqual(manifest['config']['jpeg_quality'], 80)
                self.assertFalse(manifest['masks'])
            finally:
                os.chdir(old_cwd)

    def test_missing_source_in_empty_cwd_exits_with_error(self):
        import contextlib
        import io
        import os
        from detcaptcha.cli import main as cli_main

        with tempfile.TemporaryDirectory() as tmp:
            old_cwd = Path.cwd()
            try:
                os.chdir(tmp)
                err = io.StringIO()
                with contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as ctx:
                    cli_main(['--out', 'out.jpg'])
                self.assertEqual(ctx.exception.code, 2)
                self.assertIn('No detcaptcha font bank', err.getvalue())
            finally:
                os.chdir(old_cwd)


if __name__ == '__main__':
    unittest.main()
