"""image_utils.py — PIL image helpers for preprocessing and debugging."""
from __future__ import annotations
from pathlib import Path
from typing import Optional, Tuple
from PIL import Image


def resize_to_max_pixels(image: Image.Image, max_pixels: int = 1_003_520) -> Image.Image:
    """Resize image so total pixels <= max_pixels, preserving aspect ratio."""
    w, h = image.size
    if w * h <= max_pixels:
        return image
    scale = (max_pixels / (w * h)) ** 0.5
    new_w, new_h = int(w * scale), int(h * scale)
    return image.resize((new_w, new_h), Image.LANCZOS)


def ensure_rgb(image: Image.Image) -> Image.Image:
    """Convert image to RGB if it's RGBA, grayscale, or palette mode."""
    if image.mode != "RGB":
        return image.convert("RGB")
    return image


def load_image(path: str) -> Image.Image:
    """Load a PIL image from disk."""
    return Image.open(path).copy()


def image_to_base64(image: Image.Image, fmt: str = "JPEG") -> str:
    """Encode a PIL image to base64 string (for debugging / logging)."""
    import base64, io
    buf = io.BytesIO()
    image.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode()
