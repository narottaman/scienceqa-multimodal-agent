"""Tests for src/utils/image_utils.py — 6 tests"""
import pytest
from PIL import Image
from src.utils.image_utils import resize_to_max_pixels, ensure_rgb, image_to_base64


def test_resize_small_image_unchanged():
    img = Image.new("RGB", (100, 100))
    result = resize_to_max_pixels(img, max_pixels=200 * 200)
    assert result.size == (100, 100)


def test_resize_large_image():
    img = Image.new("RGB", (2000, 2000))
    result = resize_to_max_pixels(img, max_pixels=100 * 100)
    w, h = result.size
    assert w * h <= 100 * 100 + 100  # small tolerance


def test_ensure_rgb_from_rgba():
    img = Image.new("RGBA", (10, 10))
    result = ensure_rgb(img)
    assert result.mode == "RGB"


def test_ensure_rgb_already_rgb():
    img = Image.new("RGB", (10, 10))
    result = ensure_rgb(img)
    assert result.mode == "RGB"


def test_ensure_rgb_from_grayscale():
    img = Image.new("L", (10, 10))
    result = ensure_rgb(img)
    assert result.mode == "RGB"


def test_image_to_base64_returns_string():
    img = Image.new("RGB", (8, 8))
    b64 = image_to_base64(img)
    assert isinstance(b64, str)
    assert len(b64) > 0
