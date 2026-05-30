from __future__ import annotations

import colorsys
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image

from app.services.image_analyzer import CharacterProfile


Color = tuple[int, int, int]
RGBA = tuple[int, int, int, int]
TARGET_SIZE = (96, 96)


class CustomLayerGenerationError(RuntimeError):
    """Raised when custom reference layers cannot be composed."""


@dataclass(frozen=True)
class CustomLayerPaths:
    skintone: Path
    tshirt: Path
    pants: Path
    shoes: Path


def generate_custom_layer_sprite_sheet(
    layer_paths: CustomLayerPaths,
    character_profile: CharacterProfile,
    output_width: int = 96,
    output_height: int = 96,
) -> bytes:
    if (output_width, output_height) != TARGET_SIZE:
        raise CustomLayerGenerationError("Custom layer generation only supports 96x96 output")

    palette = _target_palette(character_profile)
    output = Image.new("RGBA", TARGET_SIZE, (0, 0, 0, 0))

    for layer_name, path in (
        ("pants", layer_paths.pants),
        ("shoes", layer_paths.shoes),
        ("tshirt", layer_paths.tshirt),
        ("skintone", layer_paths.skintone),
    ):
        layer = _load_layer(path, layer_name)
        recolored = _recolor_layer(layer, layer_name, palette)
        output.alpha_composite(recolored)

    buffer = BytesIO()
    output.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _load_layer(path: Path, layer_name: str) -> Image.Image:
    if not path.exists():
        raise CustomLayerGenerationError(f"Missing {layer_name} layer: {path}")
    try:
        image = Image.open(path).convert("RGBA")
    except OSError as exc:
        raise CustomLayerGenerationError(f"{layer_name} layer could not be opened") from exc
    if image.size != TARGET_SIZE:
        raise CustomLayerGenerationError(f"{layer_name} layer must be 96x96")
    if _visible_pixel_count(image) < 8:
        raise CustomLayerGenerationError(f"{layer_name} layer does not contain enough visible pixels")
    return image


def _target_palette(profile: CharacterProfile) -> dict[str, Color]:
    return {
        "outline": _outline_color(profile),
        "skin": profile.skin_tone,
        "hair": profile.hair_color,
        "top": profile.top_color,
        "bottom": profile.bottom_color,
        "shoes": profile.shoes_color,
        "detail": (245, 245, 245),
    }


def _outline_color(profile: CharacterProfile) -> Color:
    return _shade_rgb(min((profile.hair_color, profile.bottom_color, profile.shoes_color), key=_luminance), 0.24)


def _recolor_layer(layer: Image.Image, layer_name: str, palette: dict[str, Color]) -> Image.Image:
    output = Image.new("RGBA", layer.size, (0, 0, 0, 0))
    source = layer.load()
    target = output.load()
    midpoint = _semantic_midpoint(layer, layer_name)

    for y in range(layer.height):
        for x in range(layer.width):
            red, green, blue, alpha = source[x, y]
            if alpha < 32:
                continue

            source_color = (red, green, blue)
            category = _classify_layer_pixel(layer_name, x, y, source_color)
            target[x, y] = _recolor_pixel(source_color, alpha, category, midpoint.get(category, 100.0), palette)

    return output


def _semantic_midpoint(layer: Image.Image, layer_name: str) -> dict[str, float]:
    pixels = layer.load()
    values: dict[str, list[float]] = {}
    for y in range(layer.height):
        for x in range(layer.width):
            red, green, blue, alpha = pixels[x, y]
            if alpha < 32:
                continue
            source_color = (red, green, blue)
            category = _classify_layer_pixel(layer_name, x, y, source_color)
            if category in {"outline", "detail"}:
                continue
            values.setdefault(category, []).append(_luminance(source_color))

    midpoints: dict[str, float] = {}
    for category, luminances in values.items():
        if luminances:
            midpoints[category] = max(24.0, float(np.median(np.array(luminances, dtype=np.float32))))
    return midpoints


def _classify_layer_pixel(layer_name: str, x: int, y: int, color: Color) -> str:
    if _is_outline_pixel(color):
        return "outline"
    if _is_light_detail(color):
        return "detail"
    if layer_name == "skintone":
        if _is_skin_template_pixel(color):
            return "skin"
        if y % 32 <= 15:
            return "hair"
        return "skin"
    if layer_name == "tshirt":
        return "top"
    if layer_name == "pants":
        return "bottom"
    if layer_name == "shoes":
        return "shoes"
    return "detail"


def _recolor_pixel(
    source_color: Color,
    alpha: int,
    category: str,
    source_midpoint: float,
    palette: dict[str, Color],
) -> RGBA:
    if category == "detail":
        return (*palette["detail"], alpha)

    if category == "outline":
        factor = _bucket_factor(_luminance(source_color) / 28, (0.58, 0.76, 0.96, 1.12))
        return (*_shade_rgb(palette["outline"], factor), alpha)

    raw_factor = _luminance(source_color) / max(1.0, source_midpoint)
    buckets = {
        "skin": (0.72, 0.86, 1.0, 1.12, 1.24),
        "hair": (0.46, 0.64, 0.82, 1.0, 1.18, 1.34),
        "top": (0.54, 0.72, 0.88, 1.0, 1.16, 1.32),
        "bottom": (0.5, 0.68, 0.84, 1.0, 1.16, 1.32),
        "shoes": (0.48, 0.66, 0.84, 1.0, 1.16),
    }
    strengths = {
        "skin": 0.56,
        "hair": 0.38,
        "top": 0.38,
        "bottom": 0.36,
        "shoes": 0.4,
    }
    factor = _bucket_factor(raw_factor, buckets.get(category, (1.0,)))
    strength = strengths.get(category, 0.4)
    target_color = palette[category]
    if _luminance(target_color) < 60:
        strength *= 0.72
    final_factor = 1.0 + ((factor - 1.0) * strength)
    return (*_shade_rgb(target_color, final_factor), alpha)


def _visible_pixel_count(image: Image.Image) -> int:
    alpha = np.array(image.getchannel("A"), dtype=np.uint8)
    return int((alpha > 32).sum())


def _is_outline_pixel(color: Color) -> bool:
    return _luminance(color) < 28


def _is_light_detail(color: Color) -> bool:
    return _luminance(color) > 232 and max(color) - min(color) < 32


def _is_skin_template_pixel(color: Color) -> bool:
    red, green, blue = color
    if red < 80 or green < 45 or blue < 24:
        return False
    if red < green * 0.88 or red < blue * 1.04:
        return False
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    return (hue <= 0.16 or hue >= 0.93) and 0.12 <= saturation <= 0.78 and value >= 0.25


def _shade_rgb(color: Color, factor: float) -> Color:
    if factor <= 1:
        return (
            _clamp(color[0] * factor),
            _clamp(color[1] * factor),
            _clamp(color[2] * factor),
        )
    if _luminance(color) < 96:
        return (
            _clamp(color[0] * factor),
            _clamp(color[1] * factor),
            _clamp(color[2] * factor),
        )
    amount = min(1.0, factor - 1.0)
    return (
        _clamp(color[0] + (255 - color[0]) * amount),
        _clamp(color[1] + (255 - color[1]) * amount),
        _clamp(color[2] + (255 - color[2]) * amount),
    )


def _bucket_factor(value: float, buckets: tuple[float, ...]) -> float:
    return min(buckets, key=lambda bucket: abs(bucket - value))


def _luminance(color: Color) -> float:
    return color[0] * 0.299 + color[1] * 0.587 + color[2] * 0.114


def _clamp(value: float) -> int:
    return max(0, min(255, int(round(value))))
