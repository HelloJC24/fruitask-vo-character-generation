from __future__ import annotations

import colorsys
from io import BytesIO
from pathlib import Path

from PIL import Image

from app.services.image_analyzer import CharacterProfile


Color = tuple[int, int, int]
RGBA = tuple[int, int, int, int]


class ProfileGenerationError(RuntimeError):
    """Raised when a profile image cannot be generated."""


def generate_profile_image(
    profile_template_path: Path,
    character_profile: CharacterProfile,
    hairstyle_style: str | None = None,
) -> bytes:
    if not profile_template_path.exists():
        raise ProfileGenerationError(f"Profile template not found: {profile_template_path}")

    try:
        template = Image.open(profile_template_path).convert("RGBA")
    except OSError as exc:
        raise ProfileGenerationError("Profile template could not be opened") from exc

    palette = _target_palette(character_profile)
    hair_bounds = _profile_hair_bounds(template)
    output = Image.new("RGBA", template.size, (0, 0, 0, 0))
    source = template.load()
    target = output.load()

    for y in range(template.height):
        for x in range(template.width):
            red, green, blue, alpha = source[x, y]
            if alpha < 32:
                continue
            color = (red, green, blue)
            category = _classify_profile_pixel(x, y, color, hair_bounds)
            category = _category_for_top_style(category, character_profile.top_style, x, y)
            if category == "hair" and not _keep_hair_pixel_for_style(x, y, hair_bounds, hairstyle_style):
                if _inside_profile_head(x, y, hair_bounds):
                    target[x, y] = _recolor_profile_pixel(color, alpha, "skin", palette)
                continue
            target[x, y] = _recolor_profile_pixel(color, alpha, category, palette)

    return _to_png_bytes(output)


def _target_palette(profile: CharacterProfile) -> dict[str, Color]:
    inner_top_color = profile.top_color if _unifies_inner_top(profile.top_style) else profile.inner_top_color
    return {
        "outline": _outline_color(profile),
        "skin": profile.skin_tone,
        "hair": profile.hair_color,
        "top": profile.top_color,
        "inner_top": inner_top_color,
        "bottom": profile.bottom_color,
        "shoes": profile.shoes_color,
        "shadow": (144, 146, 198),
        "detail": (245, 245, 245),
    }


def _outline_color(profile: CharacterProfile) -> Color:
    candidates = [profile.hair_color, profile.bottom_color, profile.shoes_color]
    return _shade_rgb(min(candidates, key=_luminance), 0.24)


def _profile_hair_bounds(template: Image.Image) -> tuple[int, int, int, int]:
    pixels = template.load()
    points: list[tuple[int, int]] = []
    for y in range(template.height):
        for x in range(template.width):
            red, green, blue, alpha = pixels[x, y]
            if alpha < 32:
                continue
            if _is_profile_hair_color((red, green, blue)) and y < int(template.height * 0.46):
                points.append((x, y))
    if not points:
        return (0, 0, template.width - 1, int(template.height * 0.42))

    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _classify_profile_pixel(
    x: int,
    y: int,
    color: Color,
    hair_bounds: tuple[int, int, int, int],
) -> str:
    hue, saturation, value = colorsys.rgb_to_hsv(color[0] / 255, color[1] / 255, color[2] / 255)
    degrees = hue * 360
    luminance = _luminance(color)

    if _is_profile_shadow_pixel(x, y, color):
        return "shadow"
    if luminance < 34:
        return "outline"
    if _is_profile_hair_color(color) and y <= hair_bounds[3] + 8:
        return "hair"

    if _is_profile_skin_color(color) and _is_profile_skin_region(x, y):
        return "skin"
    if y >= 430 and value < 0.45:
        return "shoes"
    if y >= 295 and _is_profile_lower_body_region(x, y):
        return "bottom"
    if _is_profile_inner_top_color(color) and 165 <= y <= 365:
        return "inner_top"
    if 215 <= degrees <= 265 and saturation >= 0.16 and 160 <= y <= 370:
        return "top"
    if 12 <= degrees <= 48 and saturation >= 0.16 and 295 <= y <= 470:
        if y >= 430 and value < 0.45:
            return "shoes"
        return "bottom"
    if y >= 420 and value < 0.42:
        return "shoes"
    if 150 <= y <= 375:
        return "top"
    if y >= 300:
        return "bottom"
    return "outline" if luminance < 80 else "detail"


def _category_for_top_style(category: str, top_style: str, x: int, y: int) -> str:
    if _uses_short_sleeve_shape(top_style):
        category = _short_sleeve_category(category, x, y)

    if category == "inner_top" and _unifies_inner_top(top_style):
        return "top"
    return category


def _short_sleeve_category(category: str, x: int, y: int) -> str:
    if y >= 332 and 215 <= x <= 390:
        if category in {"top", "inner_top", "detail", "outline"}:
            return "bottom"
        return category

    if 264 <= y <= 345 and (x <= 248 or x >= 356):
        if category in {"top", "inner_top", "detail", "outline"}:
            return "skin"
        return category
    if 245 <= y < 264 and (x <= 224 or x >= 380):
        if category in {"top", "inner_top", "detail", "outline"}:
            return "skin"
        return category
    if 190 <= y <= 332 and 232 <= x <= 372 and category in {"outline", "detail"}:
        return "top"
    if category not in {"top", "inner_top", "detail"}:
        return category
    return category


def _uses_short_sleeve_shape(top_style: str) -> bool:
    return top_style in {"plain_tshirt", "short_sleeve"}


def _unifies_inner_top(top_style: str) -> bool:
    return top_style in {"plain_tshirt", "short_sleeve", "long_sleeve"}


def _is_profile_skin_region(x: int, y: int) -> bool:
    if y < 250:
        return True
    if 285 <= y <= 350 and (x <= 235 or x >= 360):
        return True
    return False


def _is_profile_lower_body_region(x: int, y: int) -> bool:
    if y < 295:
        return False
    if 285 <= y <= 350 and (x <= 235 or x >= 360):
        return False
    return 220 <= x <= 375


def _is_profile_hair_color(color: Color) -> bool:
    hue, saturation, value = colorsys.rgb_to_hsv(color[0] / 255, color[1] / 255, color[2] / 255)
    degrees = hue * 360
    return (degrees <= 42 or degrees >= 345) and saturation >= 0.28 and 0.08 <= value <= 0.86


def _is_profile_skin_color(color: Color) -> bool:
    red, green, blue = color
    if red < 115 or green < 58 or blue < 36:
        return False
    if red < green * 1.05 or red < blue * 1.18:
        return False
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    return (hue <= 0.14 or hue >= 0.94) and 0.20 <= saturation <= 0.78 and value >= 0.42


def _is_profile_inner_top_color(color: Color) -> bool:
    return _luminance(color) >= 145 and _saturation(color) <= 0.24


def _is_profile_shadow_pixel(x: int, y: int, color: Color) -> bool:
    hue, saturation, value = colorsys.rgb_to_hsv(color[0] / 255, color[1] / 255, color[2] / 255)
    degrees = hue * 360
    return y >= 430 and 220 <= degrees <= 270 and 0.08 <= saturation <= 0.45 and 0.24 <= value <= 0.84


def _keep_hair_pixel_for_style(
    x: int,
    y: int,
    hair_bounds: tuple[int, int, int, int],
    hairstyle_style: str | None,
) -> bool:
    style = (hairstyle_style or "").strip().lower()
    if style not in {"short", "bald"}:
        return True
    if style == "bald":
        return False

    x_min, y_min, x_max, y_max = hair_bounds
    width = max(1, x_max - x_min)
    height = max(1, y_max - y_min)
    x_pos = (x - x_min) / width
    y_pos = (y - y_min) / height

    if y_pos < 0.12 and (x_pos < 0.26 or x_pos > 0.74):
        return False
    if y_pos > 0.77 and (x_pos < 0.22 or x_pos > 0.78):
        return False
    return True


def _inside_profile_head(x: int, y: int, hair_bounds: tuple[int, int, int, int]) -> bool:
    x_min, y_min, x_max, y_max = hair_bounds
    center_x = (x_min + x_max) / 2
    center_y = y_min + (y_max - y_min) * 0.62
    radius_x = max(1, (x_max - x_min) * 0.42)
    radius_y = max(1, (y_max - y_min) * 0.48)
    return ((x - center_x) / radius_x) ** 2 + ((y - center_y) / radius_y) ** 2 <= 1.08


def _recolor_profile_pixel(
    source_color: Color,
    alpha: int,
    category: str,
    palette: dict[str, Color],
) -> RGBA:
    if category == "shadow":
        return (*palette["shadow"], alpha)
    if category == "detail":
        return (*palette["detail"], alpha)

    source_midpoints = {
        "outline": 28,
        "skin": 205,
        "hair": 95,
        "top": 75,
        "inner_top": 222,
        "bottom": 108,
        "shoes": 62,
    }
    buckets = {
        "outline": (0.56, 0.72, 0.9, 1.08),
        "skin": (0.72, 0.86, 1.0, 1.12, 1.24),
        "hair": (0.48, 0.64, 0.82, 1.0, 1.16, 1.34),
        "top": (0.48, 0.66, 0.84, 1.0, 1.18, 1.36),
        "inner_top": (0.78, 0.9, 1.0, 1.1, 1.2),
        "bottom": (0.52, 0.7, 0.86, 1.0, 1.15, 1.3),
        "shoes": (0.48, 0.66, 0.84, 1.0, 1.16),
    }
    midpoint = source_midpoints.get(category, 100)
    raw_factor = _luminance(source_color) / midpoint
    factor = min(buckets.get(category, (1.0,)), key=lambda bucket: abs(bucket - raw_factor))
    factor = _shade_strength(category, palette[category], factor)
    return (*_shade_rgb(palette[category], factor), alpha)


def _shade_strength(category: str, target_color: Color, factor: float) -> float:
    strengths = {
        "outline": 0.46,
        "skin": 0.58,
        "hair": 0.42,
        "top": 0.42,
        "inner_top": 0.42,
        "bottom": 0.4,
        "shoes": 0.44,
    }
    strength = strengths.get(category, 0.42)
    if _luminance(target_color) < 60:
        strength *= 0.72
    return 1.0 + ((factor - 1.0) * strength)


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


def _luminance(color: Color) -> float:
    return color[0] * 0.299 + color[1] * 0.587 + color[2] * 0.114


def _saturation(color: Color) -> float:
    return colorsys.rgb_to_hsv(color[0] / 255, color[1] / 255, color[2] / 255)[1]


def _clamp(value: float) -> int:
    return max(0, min(255, int(round(value))))


def _to_png_bytes(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()
