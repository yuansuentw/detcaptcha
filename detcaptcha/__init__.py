"""detcaptcha: Deterministic synthetic text CAPTCHA generator with COCO/YOLO/mask outputs."""

from detcaptcha.font_export import DEFAULT_ALPHABET, SCHEMA_FONT_BANK, export_font
from detcaptcha.generator import DEFAULT_CONFIG, build_dataset, generate, generate_batch, generate_text, load_font_bank
from detcaptcha.perspective import flatten_cubic, homography_from_rect, project_point, warp_subpaths

__all__ = [
    'DEFAULT_ALPHABET',
    'DEFAULT_CONFIG',
    'SCHEMA_FONT_BANK',
    'build_dataset',
    'export_font',
    'flatten_cubic',
    'generate',
    'generate_batch',
    'generate_text',
    'homography_from_rect',
    'load_font_bank',
    'project_point',
    'warp_subpaths',
]
