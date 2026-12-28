"""Open a picture for a metric, in an evaluation and later behind a gate.

A threshold holds only for scores made the same way, so both use this one function.
"""

from __future__ import annotations

import struct
from pathlib import Path


def open_image(path: str | Path):
    """The picture as the Label screen shows it, so a metric judges what the person judged.

    A camera can store a photograph sideways and record in its EXIF data how to turn it.
    Chrome follows that for JPEG and PNG, but not for WebP or for an orientation in XMP.
    `ImageOps.exif_transpose` follows all of them and raises on some damaged EXIF data.
    """
    from PIL import Image  # noqa: PLC0415 — the metrics extra; see AGENTS.md

    with Image.open(path) as image:
        pixels = image.convert("RGB")
        if image.format == "WEBP" or "exif" not in image.info:
            return pixels
        exif = Image.Exif()
        try:
            exif.load(image.info["exif"])
        except (SyntaxError, struct.error):
            # Unreadable EXIF data turns nothing in a browser either.
            return pixels
    turn = {
        2: Image.Transpose.FLIP_LEFT_RIGHT,
        3: Image.Transpose.ROTATE_180,
        4: Image.Transpose.FLIP_TOP_BOTTOM,
        5: Image.Transpose.TRANSPOSE,
        6: Image.Transpose.ROTATE_270,
        7: Image.Transpose.TRANSVERSE,
        8: Image.Transpose.ROTATE_90,
    }.get(exif.get(0x0112))  # the EXIF orientation tag
    return pixels if turn is None else pixels.transpose(turn)
