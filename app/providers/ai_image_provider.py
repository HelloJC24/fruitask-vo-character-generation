from __future__ import annotations

import colorsys
from io import BytesIO
from pathlib import Path

from PIL import Image

from app.providers.base import ProviderError, SpriteSheetProvider
from app.services.image_analyzer import CharacterProfile


Color = tuple[int, int, int]
RGBA = tuple[int, int, int, int]
HEAD_BASE_MAX_LOCAL_Y = 11


def _clamp(value: float) -> int:
    return max(0, min(255, int(round(value))))


def _luminance(color: Color) -> float:
    return color[0] * 0.299 + color[1] * 0.587 + color[2] * 0.114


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


def _color_with_alpha(color: Color, alpha: int) -> RGBA:
    return color[0], color[1], color[2], alpha


def _load_optional_layer(path: Path, label: str) -> Image.Image:
    if not path.exists():
        raise ProviderError(f"{label.capitalize()} not found: {path}")
    try:
        layer = Image.open(path).convert("RGBA")
    except OSError as exc:
        raise ProviderError(f"{label.capitalize()} could not be opened") from exc
    if layer.size != (96, 96):
        raise ProviderError(f"{label.capitalize()} must be a 96x96 PNG")
    return layer


class ProceduralPixelSpriteProvider(SpriteSheetProvider):
    """Local provider that recolors the reference sprite sheet while preserving its pixels."""

    async def generate_sprite_sheet(
        self,
        input_image_bytes: bytes,
        reference_image_path: Path,
        character_description: str,
        output_width: int = 96,
        output_height: int = 96,
        character_profile: CharacterProfile | None = None,
        hair_layer_path: Path | None = None,
        head_overlay_path: Path | None = None,
    ) -> bytes:
        if not reference_image_path.exists():
            raise ProviderError(f"Reference image not found: {reference_image_path}")
        if output_width != 96 or output_height != 96:
            raise ProviderError("This provider only supports 96x96 sprite sheets")
        if character_profile is None:
            raise ProviderError("Character analysis is required for procedural generation")

        try:
            template = Image.open(reference_image_path).convert("RGBA")
        except OSError as exc:
            raise ProviderError("Reference image could not be opened") from exc

        if template.size != (output_width, output_height):
            template = template.resize((output_width, output_height), Image.Resampling.NEAREST)

        hair_layer = _load_optional_layer(hair_layer_path, "hair layer") if hair_layer_path is not None else None
        head_overlay = _load_optional_layer(head_overlay_path, "head overlay") if head_overlay_path is not None else None

        recolored = self._recolor_template(template, character_profile, hair_layer, head_overlay)
        output = BytesIO()
        recolored.save(output, format="PNG")
        return output.getvalue()

    def _recolor_template(
        self,
        template: Image.Image,
        profile: CharacterProfile,
        hair_layer: Image.Image | None = None,
        head_overlay: Image.Image | None = None,
    ) -> Image.Image:
        palette = self._target_palette(profile)
        output = Image.new("RGBA", template.size, (0, 0, 0, 0))
        source = template.load()
        target = output.load()
        replace_reference_hair = hair_layer is not None or head_overlay is not None

        for y in range(template.height):
            for x in range(template.width):
                red, green, blue, alpha = source[x, y]
                if alpha < 32:
                    continue

                rgb = (red, green, blue)
                if replace_reference_hair and self._is_reference_hair_replacement_pixel(x, y, rgb):
                    target[x, y] = self._recolor_head_base_pixel(x, y, alpha, palette)
                    continue

                category = self._classify_template_pixel(x, y, rgb)
                category = _category_for_top_style(category, profile.top_style, x, y)
                target[x, y] = self._recolor_pixel(rgb, alpha, category, palette)

        if head_overlay is not None:
            self._apply_semantic_layer(output, head_overlay, "skin", palette)
        if hair_layer is not None:
            self._apply_semantic_layer(output, hair_layer, "hair", palette, skin_protection_template=template)
            self._fill_exposed_head_base(output, template, hair_layer, palette)

        return output

    def _target_palette(self, profile: CharacterProfile) -> dict[str, Color]:
        inner_top_color = profile.top_color if _unifies_inner_top(profile.top_style) else profile.inner_top_color
        return {
            "outline": self._outline_color(profile),
            "skin": profile.skin_tone,
            "hair": profile.hair_color,
            "top": profile.top_color,
            "inner_top": inner_top_color,
            "bottom": profile.bottom_color,
            "shoes": profile.shoes_color,
            "accessory": profile.accessory_colors[0] if profile.accessory_colors else profile.top_color,
        }

    def _outline_color(self, profile: CharacterProfile) -> Color:
        candidates = [profile.hair_color, profile.bottom_color, profile.shoes_color]
        darkest = min(candidates, key=_luminance)
        return _shade_rgb(darkest, 0.26)

    def _classify_template_pixel(self, x: int, y: int, color: Color) -> str:
        local_x = x % 32
        local_y = y % 32
        frame_row = y // 32

        is_skin = _is_skin_template_pixel(color)
        is_outline = _is_reference_outline(color)
        if (
            self._is_face_pixel(local_x, local_y, frame_row, is_skin)
            or self._is_hand_or_neck_pixel(local_x, local_y, is_skin)
        ):
            return "skin"

        if _is_reference_accessory_template_pixel(local_x, local_y, color):
            return "accessory"

        if _is_reference_inner_top_template_pixel(local_x, local_y, color):
            return "inner_top"

        if _is_light_detail(color):
            return "detail"

        if local_y >= 29 and _is_reference_shadow_template_pixel(color):
            return "shadow"

        if local_y >= 28 and _is_reference_shoe_template_pixel(color):
            return "shoes"

        if local_y >= 23 and _is_reference_bottom_template_pixel(color):
            return "bottom"

        if local_y <= 24 and _is_reference_top_template_pixel(color):
            return "top"

        if local_y <= 16:
            if is_outline:
                return "outline"
            return "hair"

        if local_y <= 24:
            if is_outline and (local_x <= 7 or local_x >= 24):
                return "outline"
            return "top"

        if local_y <= 28:
            if is_outline and (local_x <= 8 or local_x >= 23):
                return "outline"
            return "bottom"

        if local_y >= 29:
            return "shoes"

        if is_outline:
            return "outline"
        return "shoes"

    def _is_face_pixel(self, local_x: int, local_y: int, frame_row: int, is_skin: bool) -> bool:
        if frame_row == 2:
            return False
        if not (8 <= local_y <= 15 and 9 <= local_x <= 23):
            return False
        return is_skin

    def _is_hand_or_neck_pixel(self, local_x: int, local_y: int, is_skin: bool) -> bool:
        if not is_skin:
            return False
        if 16 <= local_y <= 18 and 12 <= local_x <= 20:
            return True
        if not (19 <= local_y <= 25):
            return False
        return local_x <= 11 or local_x >= 20

    def _is_reference_hair_replacement_pixel(self, x: int, y: int, color: Color) -> bool:
        local_x = x % 32
        local_y = y % 32
        frame_row = y // 32
        if local_y > HEAD_BASE_MAX_LOCAL_Y:
            return False
        is_skin = _is_skin_template_pixel(color)
        if self._is_face_pixel(local_x, local_y, frame_row, is_skin):
            return False
        if self._is_face_feature_pixel(local_x, local_y, frame_row, color):
            return False
        return self._classify_template_pixel(x, y, color) in {"hair", "outline"}

    def _recolor_head_base_pixel(
        self,
        x: int,
        y: int,
        alpha: int,
        palette: dict[str, Color],
    ) -> RGBA:
        local_x = x % 32
        local_y = y % 32
        center_distance = abs(local_x - 16) / 12
        top_shadow = max(0.0, (8 - local_y) / 8)
        side_shadow = max(0.0, center_distance - 0.55)
        factor = 1.02 - (top_shadow * 0.18) - (side_shadow * 0.35)
        if local_y <= 4 or local_x <= 7 or local_x >= 24:
            factor *= 0.82
        return _color_with_alpha(_shade_rgb(palette["skin"], max(0.62, factor)), alpha)

    def _apply_semantic_layer(
        self,
        output: Image.Image,
        layer: Image.Image,
        category: str,
        palette: dict[str, Color],
        skin_protection_template: Image.Image | None = None,
    ) -> None:
        target = output.load()
        source = layer.load()
        protection = skin_protection_template.load() if skin_protection_template is not None else None
        for y in range(output.height):
            for x in range(output.width):
                red, green, blue, alpha = source[x, y]
                if alpha < 32:
                    continue
                if category == "hair" and protection is not None:
                    protected_red, protected_green, protected_blue, protected_alpha = protection[x, y]
                    if protected_alpha >= 32 and self._is_reference_hair_overlay_protected_pixel(
                        x,
                        y,
                        (protected_red, protected_green, protected_blue),
                    ):
                        continue
                target[x, y] = self._recolor_pixel((red, green, blue), alpha, category, palette)

    def _fill_exposed_head_base(
        self,
        output: Image.Image,
        template: Image.Image,
        hair_layer: Image.Image,
        palette: dict[str, Color],
    ) -> None:
        target = output.load()
        reference = template.load()
        hair_pixels = hair_layer.load()
        for y in range(output.height):
            local_y = y % 32
            if local_y > 7:
                continue
            for x in range(output.width):
                _, _, _, output_alpha = target[x, y]
                if output_alpha < 32 or hair_pixels[x, y][3] >= 32:
                    continue

                ref_red, ref_green, ref_blue, ref_alpha = reference[x, y]
                if ref_alpha < 32:
                    continue
                if not self._is_reference_hair_replacement_pixel(x, y, (ref_red, ref_green, ref_blue)):
                    continue

                nearest_hair = self._nearest_hair_layer_pixel(hair_layer, x, y, radius=2)
                if nearest_hair is None:
                    continue
                target[x, y] = self._recolor_pixel(nearest_hair, output_alpha, "hair", palette)

    def _nearest_hair_layer_pixel(
        self,
        hair_layer: Image.Image,
        x: int,
        y: int,
        radius: int,
    ) -> Color | None:
        pixels = hair_layer.load()
        best_pixel: tuple[int, int, int, int] | None = None
        best_distance: int | None = None
        frame_left = (x // 32) * 32
        frame_top = (y // 32) * 32
        frame_right = frame_left + 31
        frame_bottom = frame_top + 31
        for dy in range(-radius, radius + 1):
            candidate_y = y + dy
            if candidate_y < frame_top or candidate_y > frame_bottom:
                continue
            for dx in range(-radius, radius + 1):
                candidate_x = x + dx
                if candidate_x < frame_left or candidate_x > frame_right:
                    continue
                red, green, blue, alpha = pixels[candidate_x, candidate_y]
                if alpha < 32:
                    continue
                distance = abs(dx) + abs(dy)
                if best_distance is None or distance < best_distance:
                    best_distance = distance
                    best_pixel = (red, green, blue, alpha)
        if best_pixel is None:
            return None
        return best_pixel[0], best_pixel[1], best_pixel[2]

    def _is_reference_hair_overlay_protected_pixel(self, x: int, y: int, color: Color) -> bool:
        local_x = x % 32
        local_y = y % 32
        frame_row = y // 32
        if self._is_face_feature_pixel(local_x, local_y, frame_row, color):
            return True
        is_skin = _is_skin_template_pixel(color)
        if frame_row != 2 and is_skin and 8 <= local_y <= 16 and 9 <= local_x <= 23:
            return True
        return self._is_hand_or_neck_pixel(
            local_x,
            local_y,
            is_skin,
        )

    def _is_face_feature_pixel(self, local_x: int, local_y: int, frame_row: int, color: Color) -> bool:
        if frame_row == 2:
            return False
        if not (8 <= local_y <= 16 and 10 <= local_x <= 23):
            return False
        if _is_skin_template_pixel(color):
            return False
        return sum(color) < 190

    def _recolor_pixel(
        self,
        source_color: Color,
        alpha: int,
        category: str,
        palette: dict[str, Color],
    ) -> RGBA:
        if category == "detail":
            return _color_with_alpha((245, 245, 245), alpha)

        if category == "shadow":
            return _color_with_alpha(source_color, alpha)

        if category == "outline":
            factor = _bucket_factor(_luminance(source_color) / 26, (0.54, 0.72, 0.9, 1.08))
            return _color_with_alpha(_shade_rgb(palette["outline"], factor), alpha)

        source_midpoints = {
            "skin": 178,
            "hair": 82,
            "top": 82,
            "inner_top": 212,
            "bottom": 66,
            "shoes": 48,
            "accessory": 82,
        }
        source_midpoint = source_midpoints.get(category, 100)
        raw_factor = _luminance(source_color) / source_midpoint

        if category == "skin":
            factor = _semantic_shade_factor(
                category,
                raw_factor,
                palette[category],
                (0.72, 0.88, 1.0, 1.14, 1.28),
            )
        elif category == "hair":
            factor = _semantic_shade_factor(
                category,
                raw_factor,
                palette[category],
                (0.45, 0.62, 0.82, 1.0, 1.18, 1.36),
            )
        elif category == "top":
            factor = _semantic_shade_factor(
                category,
                raw_factor,
                palette[category],
                (0.5, 0.68, 0.86, 1.0, 1.18, 1.36),
            )
        elif category == "inner_top":
            factor = _semantic_shade_factor(
                category,
                raw_factor,
                palette[category],
                (0.82, 0.92, 1.0, 1.08, 1.16),
            )
        elif category == "bottom":
            factor = _semantic_shade_factor(
                category,
                raw_factor,
                palette[category],
                (0.48, 0.66, 0.84, 1.0, 1.16, 1.32),
            )
        elif category == "shoes":
            factor = _semantic_shade_factor(
                category,
                raw_factor,
                palette[category],
                (0.45, 0.62, 0.82, 1.0, 1.18),
            )
        elif category == "accessory":
            factor = _semantic_shade_factor(
                category,
                raw_factor,
                palette[category],
                (0.58, 0.76, 0.92, 1.0, 1.16, 1.32),
            )
        else:
            factor = _semantic_shade_factor(
                category,
                raw_factor,
                palette[category],
                (0.64, 0.82, 1.0, 1.18),
            )

        return _color_with_alpha(_shade_rgb(palette[category], factor), alpha)


def _category_for_top_style(category: str, top_style: str, x: int, y: int) -> str:
    if _uses_short_sleeve_shape(top_style):
        local_x = x % 32
        local_y = y % 32
        frame_row = y // 32
        category = _short_sleeve_category(category, local_x, local_y, frame_row)

    if category == "inner_top" and _unifies_inner_top(top_style):
        return "top"
    return category


def _short_sleeve_category(category: str, local_x: int, local_y: int, frame_row: int) -> str:
    if _is_plain_shirt_waist_extension(local_y):
        if category in {"top", "inner_top", "accessory", "outline", "detail"}:
            return "bottom"
        return category

    if _is_plain_shirt_exposed_arm(local_x, local_y, frame_row):
        if category in {"top", "inner_top", "accessory", "outline", "detail"}:
            return "skin"
        return category

    if category not in {"top", "inner_top", "accessory"}:
        return category

    return category


def _is_plain_shirt_waist_extension(local_y: int) -> bool:
    return 21 <= local_y <= 25


def _is_plain_shirt_exposed_arm(local_x: int, local_y: int, frame_row: int) -> bool:
    if frame_row in {0, 2}:
        if 20 <= local_y <= 22 and (local_x <= 11 or local_x >= 20):
            return True
        if 18 <= local_y <= 19 and (local_x <= 9 or local_x >= 22):
            return True
        return False

    if 19 <= local_y <= 22 and (local_x <= 12 or local_x >= 22):
        return True
    return 17 <= local_y <= 18 and (local_x <= 10 or local_x >= 24)


def _uses_short_sleeve_shape(top_style: str) -> bool:
    return top_style in {"plain_tshirt", "short_sleeve"}


def _unifies_inner_top(top_style: str) -> bool:
    return top_style in {"plain_tshirt", "short_sleeve", "long_sleeve"}


def _is_light_detail(color: Color) -> bool:
    red, green, blue = color
    return _luminance(color) > 226 and max(color) - min(color) < 34


def _bucket_factor(value: float, buckets: tuple[float, ...]) -> float:
    return min(buckets, key=lambda bucket: abs(bucket - value))


def _semantic_shade_factor(
    category: str,
    raw_factor: float,
    target_color: Color,
    buckets: tuple[float, ...],
) -> float:
    factor = _bucket_factor(raw_factor, buckets)
    strengths = {
        "skin": 0.56,
        "hair": 0.34,
        "top": 0.34,
        "inner_top": 0.42,
        "bottom": 0.34,
        "shoes": 0.42,
        "accessory": 0.38,
    }
    strength = strengths.get(category, 0.42)
    if _luminance(target_color) < 60:
        strength *= 0.7

    return 1.0 + ((factor - 1.0) * strength)


def _is_reference_outline(color: Color) -> bool:
    return _luminance(color) < 18


def _is_skin_template_pixel(color: Color) -> bool:
    red, green, blue = color
    if _luminance(color) < 112:
        return False
    if red < 95 or green < 55 or blue < 25:
        return False
    if red < green * 0.92 or red < blue * 1.08:
        return False
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    return (hue <= 0.16 or hue >= 0.93) and 0.14 <= saturation <= 0.74 and value >= 0.32


def _is_reference_inner_top_template_pixel(local_x: int, local_y: int, color: Color) -> bool:
    if not (14 <= local_y <= 25 and 9 <= local_x <= 23):
        return False
    red, green, blue = color
    saturation = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)[1]
    return _luminance(color) >= 150 and saturation <= 0.22


def _is_reference_accessory_template_pixel(local_x: int, local_y: int, color: Color) -> bool:
    if not (17 <= local_y <= 25 and 10 <= local_x <= 22):
        return False
    red, green, blue = color
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    degrees = hue * 360
    return (degrees <= 8 or degrees >= 340) and saturation >= 0.34 and value >= 0.18


def _is_reference_top_template_pixel(color: Color) -> bool:
    red, green, blue = color
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    degrees = hue * 360
    return 210 <= degrees <= 260 and saturation >= 0.18 and value >= 0.1


def _is_reference_bottom_template_pixel(color: Color) -> bool:
    red, green, blue = color
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    degrees = hue * 360
    return 15 <= degrees <= 42 and saturation >= 0.24 and value >= 0.14


def _is_reference_shoe_template_pixel(color: Color) -> bool:
    red, green, blue = color
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    degrees = hue * 360
    return 225 <= degrees <= 270 and 0.12 <= saturation <= 0.5 and value >= 0.22


def _is_reference_shadow_template_pixel(color: Color) -> bool:
    red, green, blue = color
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    degrees = hue * 360
    return 225 <= degrees <= 270 and 0.08 <= saturation <= 0.46 and 0.22 <= value <= 0.86


class ExternalAIImageProvider(SpriteSheetProvider):
    def __init__(self, provider_name: str, api_key: str | None) -> None:
        self.provider_name = provider_name
        self.api_key = api_key

    async def generate_sprite_sheet(
        self,
        input_image_bytes: bytes,
        reference_image_path: Path,
        character_description: str,
        output_width: int = 96,
        output_height: int = 96,
        character_profile: CharacterProfile | None = None,
        hair_layer_path: Path | None = None,
        head_overlay_path: Path | None = None,
    ) -> bytes:
        raise ProviderError(
            f"AI_IMAGE_PROVIDER={self.provider_name!r} is configured, but no external "
            "image provider adapter is implemented yet. Use AI_IMAGE_PROVIDER=procedural "
            "or add provider-specific API code in app/providers/ai_image_provider.py."
        )


def build_provider(provider_name: str, api_key: str | None = None) -> SpriteSheetProvider:
    normalized = (provider_name or "procedural").strip().lower()
    if normalized in {"procedural", "local", "none"}:
        return ProceduralPixelSpriteProvider()
    return ExternalAIImageProvider(normalized, api_key)
