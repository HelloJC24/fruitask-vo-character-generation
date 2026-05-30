from __future__ import annotations

import colorsys
import os
from dataclasses import dataclass
from io import BytesIO
from typing import Callable

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.services.human_parser import HumanParseResult, parse_human
from app.services.segmentation_color_extractor import SegmentationColorResult, extract_segmented_part_colors


Color = tuple[int, int, int]


class ImageAnalysisError(RuntimeError):
    """Raised when an input image cannot be analyzed."""


@dataclass(frozen=True)
class CharacterProfile:
    skin_tone: Color
    hair_color: Color
    top_color: Color
    inner_top_color: Color
    top_style: str
    bottom_color: Color
    shoes_color: Color
    accessory_colors: tuple[Color, ...]
    description: str
    analysis_debug: dict[str, str]


@dataclass(frozen=True)
class PaletteEntry:
    color: Color
    count: int


@dataclass(frozen=True)
class RegionBox:
    x_min: int
    y_min: int
    x_max: int
    y_max: int

    @property
    def width(self) -> int:
        return max(1, self.x_max - self.x_min + 1)

    @property
    def height(self) -> int:
        return max(1, self.y_max - self.y_min + 1)


@dataclass(frozen=True)
class MaskComponent:
    mask: np.ndarray
    box: RegionBox
    count: int


def analyze_character_image(image_bytes: bytes, allow_missing_hair: bool = False) -> CharacterProfile:
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGBA")
    except (UnidentifiedImageError, OSError) as exc:
        raise ImageAnalysisError("Input image could not be opened") from exc

    parser_image = image.copy()
    parser_image.thumbnail((768, 768), Image.Resampling.LANCZOS)
    parsed_human, parser_error = parse_human(parser_image)
    if parsed_human is not None:
        segmented_result = extract_segmented_part_colors(
            parser_image,
            parsed_human.segmentation,
            parsed_human.labels_to_ids,
            allow_missing_hair=allow_missing_hair,
        )
        if segmented_result is not None:
            return _profile_from_segmentation(segmented_result, parsed_human)
        parser_error = "human parser masks were incomplete or too small"

    if _parser_is_required():
        raise ImageAnalysisError(
            "Human parser color extraction failed. "
            f"Reason: {parser_error or 'unknown parser failure'}. "
            "Install parser dependencies with pip install -r requirements.txt, restart the API, "
            "and confirm detected_colors.analysis_debug.analysis_provider is human_parser. "
            "Set ALLOW_HEURISTIC_ANALYZER_FALLBACK=true only if you want approximate fallback colors."
        )

    image = image.copy()
    image.thumbnail((192, 192), Image.Resampling.LANCZOS)
    rgba = np.asarray(image, dtype=np.uint8)
    rgb = rgba[:, :, :3]
    alpha = rgba[:, :, 3]

    visible_mask = alpha > 16
    if int(visible_mask.sum()) < 20:
        raise ImageAnalysisError("Input image does not contain enough visible pixels")

    subject_mask = _build_subject_mask(rgb, visible_mask)
    if int(subject_mask.sum()) < 20:
        subject_mask = visible_mask

    subject_box = _mask_bbox(subject_mask)
    x_min, y_min, x_max, y_max = subject_box.x_min, subject_box.y_min, subject_box.x_max, subject_box.y_max
    y_indices, x_indices = np.indices(subject_mask.shape)
    y_span = max(1, y_max - y_min)
    x_span = max(1, x_max - x_min)
    normalized_y = (y_indices - y_min) / y_span
    normalized_x = (x_indices - x_min) / x_span

    all_pixels = rgb[subject_mask]
    skin_candidate_mask = _skin_mask(rgb, subject_mask)
    face_component = _find_face_component(skin_candidate_mask, subject_box)
    face_region = face_component.mask if face_component is not None else _body_region(
        subject_mask,
        normalized_x,
        normalized_y,
        0.25,
        0.75,
        0.08,
        0.39,
    )
    hand_region = subject_mask & (normalized_y >= 0.38) & (normalized_y <= 0.72) & (
        (normalized_x <= 0.28) | (normalized_x >= 0.72)
    )
    skin_region_pixels = rgb[face_region | (hand_region & skin_candidate_mask)]
    skin_pixels = _skin_like_pixels(skin_region_pixels)
    if len(skin_pixels) < 12:
        skin_pixels = _skin_like_pixels(rgb[subject_mask])
    skin = _dominant_color(skin_pixels, fallback=(238, 184, 134), prefer="skin")

    hair_region, hair_source = _hair_region(
        subject_mask,
        skin_candidate_mask,
        normalized_x,
        normalized_y,
        subject_box,
        face_component,
    )
    hair = _dominant_hair_color(rgb[hair_region], fallback=(78, 48, 35), exclude=(skin,))

    top_region = _body_region(subject_mask, normalized_x, normalized_y, 0.18, 0.82, 0.34, 0.63)
    top = _dominant_color(
        rgb[top_region],
        fallback=(86, 111, 177),
        exclude=(skin, hair),
        reject=_is_skin_like,
        prefer="clothing",
    )

    bottom_region = _body_region(subject_mask, normalized_x, normalized_y, 0.20, 0.80, 0.62, 0.86)
    bottom = _dominant_color(
        rgb[bottom_region],
        fallback=(52, 66, 118),
        exclude=(skin, hair),
        reject=_is_skin_like,
        prefer="clothing",
    )

    shoes_region = _body_region(subject_mask, normalized_x, normalized_y, 0.10, 0.90, 0.92, 1.01)
    shoes = _dominant_color(
        rgb[shoes_region],
        fallback=(34, 30, 36),
        exclude=(skin,),
        reject=_is_skin_like,
        prefer="dark",
    )

    accessories = tuple(_accessory_colors(all_pixels, selected=(skin, hair, top, bottom, shoes))[:3])
    top_style = "plain_tshirt"
    description = _build_description(skin, hair, top, top, top_style, bottom, shoes, accessories)

    return CharacterProfile(
        skin_tone=skin,
        hair_color=hair,
        top_color=top,
        inner_top_color=top,
        top_style=top_style,
        bottom_color=bottom,
        shoes_color=shoes,
        accessory_colors=accessories,
        description=description,
        analysis_debug={
            "analysis_provider": "heuristic",
            "human_parser_fallback_reason": parser_error or "not attempted",
            "face_detected": "true" if face_component is not None else "false",
            "hair_source": hair_source,
            "top_style": top_style,
            "subject_box": f"{subject_box.x_min},{subject_box.y_min},{subject_box.x_max},{subject_box.y_max}",
        },
    )


def _profile_from_segmentation(
    result: SegmentationColorResult,
    parsed_human: HumanParseResult,
) -> CharacterProfile:
    description = _build_description(
        result.skin_tone,
        result.hair_color,
        result.top_color,
        result.inner_top_color,
        result.top_style,
        result.bottom_color,
        result.shoes_color,
        result.accessory_colors,
    )
    debug = dict(result.debug)
    debug["human_parser_provider"] = parsed_human.provider

    return CharacterProfile(
        skin_tone=result.skin_tone,
        hair_color=result.hair_color,
        top_color=result.top_color,
        inner_top_color=result.inner_top_color,
        top_style=result.top_style,
        bottom_color=result.bottom_color,
        shoes_color=result.shoes_color,
        accessory_colors=result.accessory_colors,
        description=description,
        analysis_debug=debug,
    )


def _parser_is_required() -> bool:
    provider = os.getenv("HUMAN_PARSER_PROVIDER", "fashn").strip().lower()
    if provider in {"", "none", "disabled", "off", "heuristic"}:
        return False

    allow_fallback = os.getenv("ALLOW_HEURISTIC_ANALYZER_FALLBACK", "false").strip().lower()
    return allow_fallback not in {"1", "true", "yes", "on"}


def _build_subject_mask(rgb: np.ndarray, visible_mask: np.ndarray) -> np.ndarray:
    height, width = visible_mask.shape
    # If the input already has transparency, trust the alpha channel. Running connected-component
    # cleanup on transparent art can incorrectly drop separated parts like hair, hats, or shoes.
    if int(visible_mask.sum()) < int(visible_mask.size * 0.92):
        return visible_mask.copy()

    edge_mask = np.zeros_like(visible_mask)
    edge = max(2, min(height, width) // 16)
    edge_mask[:edge, :] = True
    edge_mask[-edge:, :] = True
    edge_mask[:, :edge] = True
    edge_mask[:, -edge:] = True

    edge_pixels = rgb[edge_mask & visible_mask]
    if len(edge_pixels) < 10:
        return visible_mask.copy()

    edge_palette = _ranked_palette(edge_pixels, max_colors=8)
    max_edge_count = max((entry.count for entry in edge_palette), default=1)
    background_colors = [
        entry.color
        for entry in edge_palette
        if entry.count >= max(16, int(max_edge_count * 0.08))
    ]
    if not background_colors and edge_palette:
        background_colors = [edge_palette[0].color]
    if not background_colors:
        return visible_mask.copy()

    distances = [
        np.linalg.norm(rgb.astype(np.int16) - np.array(color, dtype=np.int16), axis=2)
        for color in background_colors
    ]
    nearest_background_distance = np.minimum.reduce(distances)
    background_mask = visible_mask & (nearest_background_distance < 42)
    subject_mask = visible_mask & ~background_mask
    if int(subject_mask.sum()) < int(visible_mask.sum()) * 0.04:
        return visible_mask.copy()

    return subject_mask


def _mask_bbox(mask: np.ndarray) -> RegionBox:
    y_indices, x_indices = np.where(mask)
    if len(x_indices) == 0 or len(y_indices) == 0:
        raise ImageAnalysisError("Input image does not contain enough visible pixels")
    return RegionBox(
        x_min=int(x_indices.min()),
        y_min=int(y_indices.min()),
        x_max=int(x_indices.max()),
        y_max=int(y_indices.max()),
    )


def _body_region(
    subject_mask: np.ndarray,
    normalized_x: np.ndarray,
    normalized_y: np.ndarray,
    x_min: float,
    x_max: float,
    y_min: float,
    y_max: float,
) -> np.ndarray:
    return (
        subject_mask
        & (normalized_x >= x_min)
        & (normalized_x <= x_max)
        & (normalized_y >= y_min)
        & (normalized_y <= y_max)
    )


def _skin_mask(rgb: np.ndarray, subject_mask: np.ndarray) -> np.ndarray:
    output = np.zeros(subject_mask.shape, dtype=bool)
    y_indices, x_indices = np.where(subject_mask)
    for y, x in zip(y_indices, x_indices, strict=False):
        output[y, x] = _is_skin_like(rgb[y, x])
    return output


def _find_face_component(skin_mask: np.ndarray, subject_box: RegionBox) -> MaskComponent | None:
    upper_limit = subject_box.y_min + int(subject_box.height * 0.48)
    upper_skin = skin_mask.copy()
    upper_skin[upper_limit + 1 :, :] = False
    components = _connected_components(upper_skin)
    if not components:
        return None

    subject_center_x = (subject_box.x_min + subject_box.x_max) / 2
    best_component: MaskComponent | None = None
    best_score = -1.0

    for component in components:
        if component.count < 10:
            continue
        center_x = (component.box.x_min + component.box.x_max) / 2
        center_y = (component.box.y_min + component.box.y_max) / 2
        center_penalty = abs(center_x - subject_center_x) / max(1, subject_box.width / 2)
        vertical_position = (center_y - subject_box.y_min) / max(1, subject_box.height)
        if vertical_position > 0.42:
            continue
        if center_penalty > 0.82:
            continue
        if component.box.width > subject_box.width * 0.74:
            continue
        if component.box.height > subject_box.height * 0.38:
            continue

        top_bias = 1.0 - min(0.72, vertical_position * 1.2)
        center_bias = 1.0 - min(0.74, center_penalty * 0.7)
        size_bias = min(1.0, component.count / max(10, subject_box.width * subject_box.height * 0.028))
        score = top_bias * center_bias * (0.72 + size_bias)
        if score > best_score:
            best_score = score
            best_component = component

    return best_component


def _hair_region(
    subject_mask: np.ndarray,
    skin_mask: np.ndarray,
    normalized_x: np.ndarray,
    normalized_y: np.ndarray,
    subject_box: RegionBox,
    face_component: MaskComponent | None,
) -> tuple[np.ndarray, str]:
    top_cap = _body_region(subject_mask, normalized_x, normalized_y, 0.18, 0.82, 0.00, 0.18) & ~skin_mask
    if face_component is None:
        if int(top_cap.sum()) >= 8:
            return top_cap, "top_cap"
        return _body_region(subject_mask, normalized_x, normalized_y, 0.12, 0.88, 0.00, 0.24) & ~skin_mask, "top_head_fallback"

    face = face_component.box
    x_pad = max(3, int(face.width * 0.85))
    y_above = max(4, int(face.height * 0.95))
    y_below = max(2, int(face.height * 0.22))

    x_min = max(subject_box.x_min, face.x_min - x_pad)
    x_max = min(subject_box.x_max, face.x_max + x_pad)
    y_min = max(subject_box.y_min, face.y_min - y_above)
    y_max = min(subject_box.y_max, face.y_max + y_below)

    y_indices, x_indices = np.indices(subject_mask.shape)
    region = (
        subject_mask
        & ~skin_mask
        & (x_indices >= x_min)
        & (x_indices <= x_max)
        & (y_indices >= y_min)
        & (y_indices <= y_max)
    )

    if int(region.sum()) >= 8:
        return region, "face_anchored_head"

    if int(top_cap.sum()) >= 8:
        return top_cap, "top_cap"

    return _body_region(subject_mask, normalized_x, normalized_y, 0.12, 0.88, 0.00, 0.24) & ~skin_mask, "top_head_fallback"


def _connected_components(mask: np.ndarray) -> list[MaskComponent]:
    height, width = mask.shape
    visited = np.zeros_like(mask, dtype=bool)
    components: list[MaskComponent] = []

    for start_y, start_x in zip(*np.where(mask & ~visited), strict=False):
        stack = [(int(start_y), int(start_x))]
        visited[start_y, start_x] = True
        pixels: list[tuple[int, int]] = []
        x_min = x_max = int(start_x)
        y_min = y_max = int(start_y)

        while stack:
            y, x = stack.pop()
            pixels.append((y, x))
            x_min = min(x_min, x)
            x_max = max(x_max, x)
            y_min = min(y_min, y)
            y_max = max(y_max, y)

            for neighbor_y, neighbor_x in (
                (y - 1, x),
                (y + 1, x),
                (y, x - 1),
                (y, x + 1),
                (y - 1, x - 1),
                (y - 1, x + 1),
                (y + 1, x - 1),
                (y + 1, x + 1),
            ):
                if neighbor_y < 0 or neighbor_y >= height or neighbor_x < 0 or neighbor_x >= width:
                    continue
                if visited[neighbor_y, neighbor_x] or not mask[neighbor_y, neighbor_x]:
                    continue
                visited[neighbor_y, neighbor_x] = True
                stack.append((neighbor_y, neighbor_x))

        component_mask = np.zeros_like(mask, dtype=bool)
        ys, xs = zip(*pixels, strict=False)
        component_mask[list(ys), list(xs)] = True
        components.append(
            MaskComponent(
                mask=component_mask,
                box=RegionBox(x_min=x_min, y_min=y_min, x_max=x_max, y_max=y_max),
                count=len(pixels),
            )
        )

    return components


def _dominant_color(
    pixels: np.ndarray,
    fallback: Color,
    exclude: tuple[Color, ...] = (),
    reject: Callable[[Color], bool] | None = None,
    prefer: str | None = None,
) -> Color:
    if pixels.size == 0:
        return fallback

    palette = _ranked_palette(pixels, max_colors=18)
    max_count = max((entry.count for entry in palette), default=1)

    valid_entries: list[PaletteEntry] = []
    for entry in palette:
        color = entry.color
        if any(_color_distance(color, existing) < 42 for existing in exclude):
            continue
        if reject is not None and reject(color):
            continue
        valid_entries.append(entry)

    if not valid_entries:
        return fallback

    return min(valid_entries, key=lambda entry: _candidate_score(entry, max_count, prefer)).color


def _dominant_hair_color(
    pixels: np.ndarray,
    fallback: Color,
    exclude: tuple[Color, ...] = (),
) -> Color:
    if pixels.size == 0:
        return fallback

    palette = _ranked_palette(pixels, max_colors=24)
    if not palette:
        return fallback

    max_count = max(entry.count for entry in palette)
    valid_entries: list[PaletteEntry] = []
    for entry in palette:
        color = entry.color
        if any(_color_distance(color, existing) < 42 for existing in exclude):
            continue
        if _is_skin_like(color) or _is_near_white_neutral(color):
            continue
        if entry.count < max(2, int(max_count * 0.025)):
            continue
        valid_entries.append(entry)

    if not valid_entries:
        return fallback

    dark_entries = [entry for entry in valid_entries if _luminance(entry.color) <= 95]
    if dark_entries:
        return min(dark_entries, key=lambda entry: _hair_dark_score(entry, max_count)).color

    return min(valid_entries, key=lambda entry: _candidate_score(entry, max_count, "hair")).color


def _hair_dark_score(entry: PaletteEntry, max_count: int) -> float:
    count_score = 1.0 - (entry.count / max(1, max_count))
    luminance_score = _luminance(entry.color) / 255
    saturation = colorsys.rgb_to_hsv(entry.color[0] / 255, entry.color[1] / 255, entry.color[2] / 255)[1]
    red_bias = max(0, entry.color[0] - max(entry.color[1], entry.color[2])) / 255
    return count_score * 0.48 + luminance_score * 0.78 + red_bias * 0.32 - saturation * 0.08


def _candidate_score(entry: PaletteEntry, max_count: int, prefer: str | None) -> float:
    color = entry.color
    count_score = 1.0 - (entry.count / max(1, max_count))
    score = count_score * 0.78

    if prefer == "dark":
        score += (_luminance(color) / 255) * 0.52
    elif prefer == "light":
        score += (1.0 - _luminance(color) / 255) * 0.52
    elif prefer == "skin":
        score += _skin_preference_score(color)
    elif prefer == "hair":
        score += _hair_preference_score(color)
    elif prefer == "clothing":
        score += _clothing_preference_score(color)

    return score


def _palette(pixels: np.ndarray, max_colors: int = 12) -> list[Color]:
    return [entry.color for entry in _ranked_palette(pixels, max_colors)]


def _ranked_palette(pixels: np.ndarray, max_colors: int = 12) -> list[PaletteEntry]:
    if len(pixels) == 0:
        return []
    if len(pixels) > 12000:
        indices = np.linspace(0, len(pixels) - 1, 12000, dtype=np.int64)
        pixels = pixels[indices]

    quantized = (pixels // 24).astype(np.int16)
    buckets, inverse, counts = np.unique(quantized, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(counts)[::-1]
    entries: list[PaletteEntry] = []
    for bucket_index in order[: max_colors * 3]:
        bucket_pixels = pixels[inverse == bucket_index]
        if len(bucket_pixels) == 0:
            continue
        median = np.median(bucket_pixels, axis=0)
        entries.append(
            PaletteEntry(
                color=(int(median[0]), int(median[1]), int(median[2])),
                count=int(counts[bucket_index]),
            )
        )
        if len(entries) >= max_colors:
            break
    return entries


def _accessory_colors(pixels: np.ndarray, selected: tuple[Color, ...]) -> list[Color]:
    colors: list[Color] = []
    for color in _palette(pixels, max_colors=24):
        if _luminance(color) < 18 or _luminance(color) > 242:
            continue
        if any(_color_distance(color, existing) < 50 for existing in selected + tuple(colors)):
            continue
        colors.append(color)
    return colors


def _skin_like_pixels(pixels: np.ndarray) -> np.ndarray:
    if len(pixels) == 0:
        return pixels
    mask = np.array([_is_skin_like(color) for color in pixels], dtype=bool)
    return pixels[mask]


def _is_skin_like(color: Color | np.ndarray) -> bool:
    red, green, blue = [int(value) for value in color]
    if red < 38 or green < 24 or blue < 14:
        return False
    if red < green * 0.84 or red < blue * 1.04:
        return False
    if red - green > 118:
        return False
    if max(red, green, blue) - min(red, green, blue) < 12:
        return False
    hue, saturation, value = colorsys.rgb_to_hsv(red / 255, green / 255, blue / 255)
    return (0.0 <= hue <= 0.16 or hue >= 0.93) and 0.12 <= saturation <= 0.82 and value >= 0.15


def _skin_preference_score(color: Color) -> float:
    hue, saturation, value = colorsys.rgb_to_hsv(color[0] / 255, color[1] / 255, color[2] / 255)
    luminance = _luminance(color)
    target_hue = 0.075
    hue_delta = min(abs(hue - target_hue), abs((hue + 1.0) - target_hue), abs(hue - (target_hue + 1.0)))
    dark_penalty = 1.5 if luminance < 75 else 0.0
    saturation_penalty = abs(saturation - 0.42)
    value_penalty = abs(value - 0.76)
    return hue_delta * 3.0 + saturation_penalty + value_penalty + dark_penalty


def _hair_preference_score(color: Color) -> float:
    hue, saturation, value = colorsys.rgb_to_hsv(color[0] / 255, color[1] / 255, color[2] / 255)
    luminance = _luminance(color)
    outline_penalty = 0.45 if luminance < 8 else 0.0
    skin_lightness_penalty = 1.0 if value > 0.72 and saturation < 0.55 else 0.0
    return outline_penalty + skin_lightness_penalty + (1.0 - saturation) * 0.18 + abs(luminance - 72) / 255 * 0.22


def _clothing_preference_score(color: Color) -> float:
    _, saturation, value = colorsys.rgb_to_hsv(color[0] / 255, color[1] / 255, color[2] / 255)
    luminance = _luminance(color)
    outline_penalty = 0.32 if luminance < 16 else 0.0
    highlight_penalty = 0.2 if value > 0.92 and saturation < 0.08 else 0.0
    return outline_penalty + highlight_penalty + max(0.0, saturation - 0.08) * -0.12


def _is_near_white_neutral(color: Color) -> bool:
    red, green, blue = color
    return _luminance(color) > 232 and max(red, green, blue) - min(red, green, blue) < 28


def _luminance(color: Color) -> float:
    return color[0] * 0.299 + color[1] * 0.587 + color[2] * 0.114


def _color_distance(left: Color, right: Color) -> float:
    return float(sum((left[index] - right[index]) ** 2 for index in range(3)) ** 0.5)


def _hex(color: Color) -> str:
    return f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"


def _name_color(color: Color) -> str:
    red, green, blue = [channel / 255 for channel in color]
    hue, saturation, value = colorsys.rgb_to_hsv(red, green, blue)
    lightness = "dark" if value < 0.33 else "light" if value > 0.74 else "medium"
    if saturation < 0.12:
        if value < 0.18:
            return "black"
        if value > 0.85:
            return "white"
        return f"{lightness} gray"

    degrees = hue * 360
    if 20 <= degrees < 48 and value < 0.65:
        base = "brown"
    elif degrees < 18 or degrees >= 340:
        base = "red"
    elif degrees < 48:
        base = "orange"
    elif degrees < 70:
        base = "yellow"
    elif degrees < 155:
        base = "green"
    elif degrees < 205:
        base = "cyan"
    elif degrees < 255:
        base = "blue"
    elif degrees < 300:
        base = "purple"
    else:
        base = "pink"
    return f"{lightness} {base}"


def _build_description(
    skin: Color,
    hair: Color,
    top: Color,
    inner_top: Color,
    top_style: str,
    bottom: Color,
    shoes: Color,
    accessories: tuple[Color, ...],
) -> str:
    accessory_text = ""
    if accessories:
        accessory_text = " Visible accessory accent colors include " + ", ".join(
            f"{_name_color(color)} ({_hex(color)})" for color in accessories
        ) + "."

    if top_style == "suit":
        top_text = (
            f"a {_name_color(top)} suit or jacket ({_hex(top)}), "
            f"a {_name_color(inner_top)} inner shirt ({_hex(inner_top)}), "
        )
    elif top_style == "jacket_open" or (top_style == "unknown" and _color_distance(top, inner_top) >= 38):
        top_text = (
            f"a {_name_color(top)} outer top or jacket ({_hex(top)}), "
            f"a {_name_color(inner_top)} inner shirt ({_hex(inner_top)}), "
        )
    elif top_style == "long_sleeve":
        top_text = f"a {_name_color(top)} long-sleeve top ({_hex(top)}), "
    elif top_style == "short_sleeve":
        top_text = f"a {_name_color(top)} short-sleeve top ({_hex(top)}), "
    elif top_style == "plain_tshirt":
        top_text = f"a {_name_color(top)} plain T-shirt or top ({_hex(top)}), "
    else:
        top_text = f"a {_name_color(top)} top ({_hex(top)}), "

    return (
        f"The character has {_name_color(hair)} hair ({_hex(hair)}), "
        f"{_name_color(skin)} skin tone ({_hex(skin)}), "
        f"{top_text}"
        f"{_name_color(bottom)} bottoms ({_hex(bottom)}), "
        f"and {_name_color(shoes)} shoes ({_hex(shoes)}). "
        "Keep these colors and outfit areas consistent across all frames."
        f"{accessory_text}"
    )
