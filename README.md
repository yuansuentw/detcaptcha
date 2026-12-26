# detcaptcha

English | [繁體中文](README.zh-TW.md)

A lightweight, cross-platform, deterministic synthetic text CAPTCHA generator written in pure Python, NumPy, and Pillow.

`detcaptcha` provides a cross-platform alternative to the classic ASP.NET WebForms CAPTCHA rendering pipeline (per-character projective warping, ellipse background noise, and Cardinal spline interference lines), running on Linux, macOS, and Windows without requiring Windows-only GDI+ or `System.Drawing` dependencies.

## Examples

Samples below are rendered with the open-source Liberation Sans Bold font (SIL OFL 1.1):

| Sample | Style | Command |
|---|---|---|
| ![default](docs/examples/default.jpg) | Default (dark gray bg, 1 line) | `detcaptcha --out default.jpg --text A7K3P --seed 2026` |
| ![light_bg](docs/examples/light_bg.jpg) | Light background | `detcaptcha --out light_bg.jpg --text H4N9E --seed 2027 --bg 248 --fg 30 --noise-calls 300` |
| ![heavy_noise](docs/examples/heavy_noise.jpg) | Stronger warp & 2 lines | `detcaptcha --out heavy_noise.jpg --text Q8R2X --seed 2028 --warp-x 4.5 --warp-y 4.5 --noise-calls 600 --line-count 2` |
| ![clean](docs/examples/clean.png) | Clean PNG (no clutter) | `detcaptcha --out clean.png --text C6T4V --seed 2029 --noise-calls 0 --line-count 0` |

## Features

- **Deterministic output**: Identical seeds produce byte-identical images and labels across runs and worker counts.
- **Bring Your Own Font**: No font files are bundled. Point the CLI at any local `.ttf` / `.otf` font or a cached JSON glyph bank.
- **Training-ready exports**: Generates single images (`.jpg` / `.png`) or full datasets with COCO JSON, YOLO `.txt` labels, per-character PNG masks, and SHA-256 manifests.

## Installation

```bash
pip install -e .            # Runtime only (numpy, Pillow)
pip install -e '.[fonts]'   # Adds fonttools for reading .ttf/.otf fonts directly
```

## Quick Start

### 1. Command Line (`detcaptcha`)

If `--source` is omitted, `detcaptcha` automatically searches the current working directory for a cached glyph bank (`font-bank.json` or any `*.json` bank) first, then any `*.ttf` / `.otf` font file.

> **Recommended fonts**: **Microsoft Sans Serif** is commonly used on websites with this CAPTCHA style. Other recommended fonts include: Arial, Arial Black, Comic Sans MS, Courier New, Estrangelo Edessa, Franklin Gothic Medium, Georgia, Lucida Console, Lucida Sans Unicode, Mangal, Palatino Linotype, Sylfaen, Tahoma, Times New Roman, Trebuchet MS, and Verdana.

```bash
# Generate a single image (auto-discovers font or font-bank.json in current directory)
detcaptcha --out sample.jpg --text ABC27

# Batch generate 100 images with sequential filenames (000001.jpg .. 000100.jpg)
detcaptcha --out ./batch --count 100

# Batch generate with custom filename prefix and suffix (cap_000001_v1.jpg ..)
detcaptcha --out ./batch --count 50 --prefix cap_ --suffix _v1

# Specify a font file, cache the parsed glyph bank, and generate a full COCO/YOLO dataset
detcaptcha --source /path/to/YourFont.ttf --save-bank font-bank.json \
  --out ./dataset --dataset --count 1000 --seed 2026 --workers 4
```

You can also run `python -m detcaptcha ...`, or use the standalone font exporter:

```bash
detcaptcha-build-font /path/to/YourFont.ttf --out font-bank.json
```

### 2. Common CLI Options

| Option | Default | Description |
|---|---|---|
| `-s`, `--source` (`--font`, `--bank`) | auto-search CWD | Path to `.ttf`/`.otf` font or cached `.json` glyph bank |
| `--save-bank` | none | Save parsed JSON glyph bank when reading from `.ttf`/`.otf` |
| `-o`, `--out` | `./generated` | Output directory (batch or `--dataset`), or `.jpg`/`.png` for a single image |
| `-n`, `--count` | `16` | Number of images in batch / dataset mode |
| `--prefix` / `--suffix` | `""` / `""` | Filename prefix and suffix in batch mode (`{prefix}{000001}{suffix}.{ext}`) |
| `--dataset` | off | Export full COCO / YOLO / mask dataset structure instead of flat batch images |
| `--seed` | random | Deterministic RNG seed (random each run when omitted) |
| `--workers` | `1` | Worker processes for dataset generation (`1..4`) |
| `--text` | random | Exact text to render (single-image mode only) |
| `--width` / `--height` | `200` / `60` | Output image dimensions in pixels |
| `--text-length` | `5` | Number of characters per image |
| `--bg` / `--fg` | `76` / `255` | Background and foreground gray levels (`0..255`) |
| `--warp-x` / `--warp-y` | `6.0` / `6.0` | Horizontal and vertical perspective warp divisors (larger = less warp) |
| `--noise-calls` / `--noise-size-max` | `400` / `5` | Ellipse noise draw count and max diameter |
| `--line-count` / `--line-points` | `1` / `4` | Number of spline interference lines and control points per line |
| `--line-tension` / `--line-width` | `1.75` / `1.92` | Spline tension and stroke width in pixels |
| `--jpeg-quality` | `75` | JPEG quality (`0` disables JPEG and outputs PNG) |
| `--no-masks` | off | Skip per-character PNG masks in dataset mode |
| `--config` | none | JSON string or file path for bulk parameter overrides |

### 3. Python API

```python
from detcaptcha import build_dataset, generate, generate_batch, generate_text, load_font_bank

# Generate random text with the default 27-character alphabet
text = generate_text()  # e.g. "K7P2E"

# Render a single image
bank, bank_sha = load_font_bank("font-bank.json")
gray, chars, params = generate(bank, index=0, seed=2026, forced_text=text)

# Batch generate sequential images with prefix/suffix
generate_batch("./batch", bank, count=50, prefix="cap_", suffix="_v1")

# Build a dataset with COCO/YOLO annotations
build_dataset("./dataset", "font-bank.json", count=100, seed=2026, workers=4)
```

## License

MIT License. See [LICENSE](LICENSE).
Users are responsible for ensuring they hold appropriate rights for any font files they supply.
