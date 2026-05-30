from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError


class SpritePostProcessingError(RuntimeError):
    """Raised when generated output cannot be normalized to the target sheet."""


def postprocess_sprite_sheet(
    image_bytes: bytes,
    frame_size: int = 32,
    columns: int = 3,
    rows: int = 3,
    palette_size: int = 256,
) -> bytes:
    target_size = (frame_size * columns, frame_size * rows)
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGBA")
    except (UnidentifiedImageError, OSError) as exc:
        raise SpritePostProcessingError("Generated image could not be opened") from exc

    image = _fit_to_canvas(image, target_size)
    image = _remove_solid_corner_background(image)
    image = _snap_alpha(image)
    image = _rebuild_frames(image, frame_size, columns, rows)
    if _visible_color_count(image) > palette_size:
        image = _quantize_rgba(image, colors=palette_size)

    if image.size != target_size:
        raise SpritePostProcessingError("Post-processed image has an invalid size")
    for row in range(rows):
        for column in range(columns):
            frame = image.crop(
                (
                    column * frame_size,
                    row * frame_size,
                    (column + 1) * frame_size,
                    (row + 1) * frame_size,
                )
            )
            if frame.size != (frame_size, frame_size):
                raise SpritePostProcessingError("A sprite frame has an invalid size")

    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()


def _fit_to_canvas(image: Image.Image, target_size: tuple[int, int]) -> Image.Image:
    if image.size == target_size:
        return image

    width, height = image.size
    target_width, target_height = target_size
    if width <= 0 or height <= 0:
        raise SpritePostProcessingError("Generated image has an invalid size")

    source_ratio = width / height
    target_ratio = target_width / target_height

    if abs(source_ratio - target_ratio) < 0.04:
        return image.resize(target_size, Image.Resampling.NEAREST)

    scale = max(target_width / width, target_height / height)
    resized_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    resized = image.resize(resized_size, Image.Resampling.NEAREST)
    left = max(0, (resized.width - target_width) // 2)
    top = max(0, (resized.height - target_height) // 2)
    cropped = resized.crop((left, top, left + target_width, top + target_height))
    return cropped.convert("RGBA")


def _remove_solid_corner_background(image: Image.Image) -> Image.Image:
    rgba = np.array(image, dtype=np.uint8)
    height, width, _ = rgba.shape
    corners = np.array(
        [
            rgba[0, 0],
            rgba[0, width - 1],
            rgba[height - 1, 0],
            rgba[height - 1, width - 1],
        ],
        dtype=np.uint8,
    )
    if np.any(corners[:, 3] < 220):
        return image

    background = np.median(corners[:, :3], axis=0)
    distances = np.linalg.norm(rgba[:, :, :3].astype(np.int16) - background.astype(np.int16), axis=2)
    background_mask = (rgba[:, :, 3] > 220) & (distances < 18)
    if int(background_mask.sum()) < (height * width) * 0.12:
        return image

    rgba[background_mask, 3] = 0
    return Image.fromarray(rgba, mode="RGBA")


def _snap_alpha(image: Image.Image) -> Image.Image:
    rgba = np.array(image, dtype=np.uint8)
    rgba[:, :, 3] = np.where(rgba[:, :, 3] >= 128, 255, 0).astype(np.uint8)
    return Image.fromarray(rgba, mode="RGBA")


def _rebuild_frames(image: Image.Image, frame_size: int, columns: int, rows: int) -> Image.Image:
    sheet = Image.new("RGBA", (frame_size * columns, frame_size * rows), (0, 0, 0, 0))
    for row in range(rows):
        for column in range(columns):
            frame = image.crop(
                (
                    column * frame_size,
                    row * frame_size,
                    (column + 1) * frame_size,
                    (row + 1) * frame_size,
                )
            ).resize((frame_size, frame_size), Image.Resampling.NEAREST)
            sheet.alpha_composite(frame, (column * frame_size, row * frame_size))
    return sheet


def _quantize_rgba(image: Image.Image, colors: int) -> Image.Image:
    alpha = image.getchannel("A")
    rgb = Image.new("RGB", image.size, (0, 0, 0))
    rgb.paste(image.convert("RGB"), mask=alpha)
    quantized = rgb.quantize(colors=colors, method=Image.Quantize.MEDIANCUT).convert("RGBA")
    quantized.putalpha(alpha)
    return quantized


def _visible_color_count(image: Image.Image) -> int:
    rgba = np.array(image, dtype=np.uint8)
    visible = rgba[:, :, 3] > 0
    if not np.any(visible):
        return 0
    colors = np.unique(rgba[:, :, :3][visible], axis=0)
    return int(len(colors))
