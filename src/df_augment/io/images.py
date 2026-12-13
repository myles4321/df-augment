"""Decode and encode the image bytes held in a parquet ``image`` column."""

from __future__ import annotations

from collections.abc import Mapping
from io import BytesIO
from typing import Any

from PIL import Image

_SUPPORTED_MODES = {"L", "RGB"}

ImageCell = bytes | Mapping[str, Any]


def decode_image(data: ImageCell) -> Image.Image:
    """Decode encoded image *data* into a PIL image.

    *data* is either raw encoded bytes or a Hugging Face-style
    ``{"bytes": ..., "path": ...}`` struct, from which the bytes are taken.

    Raises
    ------
    TypeError
        If *data* is neither bytes nor a struct holding bytes.
    ValueError
        If the image is not 8-bit grayscale or RGB. 16-bit medical PNGs land
        here because the transforms expect uint8.
    """
    raw = data.get("bytes") if isinstance(data, Mapping) else data
    if not isinstance(raw, bytes):
        raise TypeError(f"Expected image bytes, got {type(raw).__name__}.")

    img = Image.open(BytesIO(raw))
    if img.mode not in _SUPPORTED_MODES:
        raise ValueError(
            f"Unsupported image mode {img.mode!r}. "
            f"Accepted: {sorted(_SUPPORTED_MODES)}."
        )
    return img


def encode_image(img: Image.Image) -> bytes:
    """Encode *img* as PNG bytes, keeping its mode."""
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def encode_image_like(img: Image.Image, template: ImageCell) -> ImageCell:
    """Encode *img* in the same cell layout as *template*.

    Keeps the output column homogeneous: a struct parent yields a struct
    child. ``path`` is cleared because the parent's file does not hold the
    augmented pixels.
    """
    encoded = encode_image(img)
    if isinstance(template, Mapping):
        return {"bytes": encoded, "path": None}
    return encoded
