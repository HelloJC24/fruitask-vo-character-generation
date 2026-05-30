from __future__ import annotations

import colorsys
from dataclasses import dataclass

import numpy as np
from PIL import Image


Color = tuple[int, int, int]


@dataclass(frozen=True)
class SegmentationColorResult:
    hair_color: Color
    skin_tone: Color
    top_color: Color
    inner_top_color: Color
    top_style: str
    bottom_color: Color
    shoes_color: Color
    accessory_colors: tuple[Color, ...]
    debug: dict[str, str]


PART_LABEL_GROUPS = {
    "hair": (("hair",),),
    "skin": (("face",), ("face", "arms", "hands")),
    "top": (("top",), ("top", "dress"), ("top", "dress", "torso", "scarf")),
    "bottom": (("pants",), ("pants", "skirt"), ("pants", "skirt", "dress")),
    "shoes": (("left-shoe", "right-shoe", "shoes"), ("feet",), ("feet", "legs")),
}


def extract_segmented_part_colors(
    image: Image.Image,
    segmentation: np.ndarray,
    labels_to_ids: dict[str, int],
    allow_missing_hair: bool = False,
) -> SegmentationColorResult | None:
    rgba = np.asarray(image.convert("RGBA"), dtype=np.uint8)
    if segmentation.shape[:2] != rgba.shape[:2]:
        return None

    min_pixels = max(12, int(rgba.shape[0] * rgba.shape[1] * 0.00035))
    colors: dict[str, Color] = {}
    counts: dict[str, int] = {}
    sources: dict[str, str] = {}

    for part_name, label_groups in PART_LABEL_GROUPS.items():
        part_mask, source_labels = _first_usable_mask(segmentation, labels_to_ids, label_groups, min_pixels)
        if part_mask is None:
            if part_name == "hair" and allow_missing_hair:
                colors["hair"] = (36, 28, 24)
                counts[part_name] = 0
                sources[part_name] = "missing"
                sources[f"{part_name}_candidates"] = ""
                continue
            return None

        if part_name == "top":
            color, inner_top_color, candidates, inner_candidates, top_style, top_style_debug = _top_colors_for_mask(
                rgba,
                part_mask,
                min_pixels,
                skin_color=colors.get("skin"),
            )
            if color is None or inner_top_color is None:
                return None

            colors["top"] = color
            colors["inner_top"] = inner_top_color
            sources["top_style"] = top_style
            sources["top_style_debug"] = top_style_debug
            counts[part_name] = int(part_mask.sum())
            sources[part_name] = "+".join(source_labels)
            sources[f"{part_name}_candidates"] = ",".join(_hex(candidate) for candidate in candidates[:8])
            sources["inner_top_candidates"] = ",".join(_hex(candidate) for candidate in inner_candidates[:8])
            continue

        color, candidates = _dominant_color_for_mask(rgba, part_mask, part_name, min_pixels)
        if color is None:
            return None

        colors[part_name] = color
        counts[part_name] = int(part_mask.sum())
        sources[part_name] = "+".join(source_labels)
        sources[f"{part_name}_candidates"] = ",".join(_hex(candidate) for candidate in candidates[:8])

    accessory_colors = _extract_accessory_colors(
        rgba,
        segmentation,
        labels_to_ids,
        selected=(colors["hair"], colors["skin"], colors["top"], colors["bottom"], colors["shoes"]),
    )

    debug = {
        "analysis_provider": "human_parser",
        "parser_labels": ",".join(sorted(labels_to_ids.keys())),
    }
    for part_name in ("hair", "skin", "top", "bottom", "shoes"):
        debug[f"{part_name}_mask_pixels"] = str(counts[part_name])
        debug[f"{part_name}_source_labels"] = sources[part_name]
        debug[f"{part_name}_color_candidates"] = sources.get(f"{part_name}_candidates", "")
    debug["inner_top_color_candidates"] = sources.get("inner_top_candidates", "")
    debug["top_style"] = sources.get("top_style", "unknown")
    debug["top_style_debug"] = sources.get("top_style_debug", "")

    return SegmentationColorResult(
        hair_color=colors["hair"],
        skin_tone=colors["skin"],
        top_color=colors["top"],
        inner_top_color=colors["inner_top"],
        top_style=sources.get("top_style", "unknown"),
        bottom_color=colors["bottom"],
        shoes_color=colors["shoes"],
        accessory_colors=tuple(accessory_colors[:3]),
        debug=debug,
    )


def _first_usable_mask(
    segmentation: np.ndarray,
    labels_to_ids: dict[str, int],
    label_groups: tuple[tuple[str, ...], ...],
    min_pixels: int,
) -> tuple[np.ndarray | None, tuple[str, ...]]:
    for labels in label_groups:
        label_ids = [labels_to_ids[label] for label in labels if label in labels_to_ids]
        if not label_ids:
            continue

        mask = np.isin(segmentation, label_ids)
        if int(mask.sum()) < min_pixels:
            continue
        return mask, labels

    return None, ()


def _dominant_color_for_mask(
    rgba: np.ndarray,
    mask: np.ndarray,
    part_name: str,
    min_pixels: int,
) -> tuple[Color | None, list[Color]]:
    clean_mask = _erode_mask(mask)
    if int(clean_mask.sum()) < min_pixels:
        clean_mask = mask

    visible_mask = clean_mask & (rgba[:, :, 3] > 24)
    pixels = rgba[:, :, :3][visible_mask]
    if len(pixels) < min_pixels:
        return None, []

    pixels = _filter_pixels_for_part(pixels, part_name, min_pixels)
    if len(pixels) < min_pixels:
        return None, []

    if len(pixels) > 20000:
        indices = np.linspace(0, len(pixels) - 1, 20000, dtype=np.int64)
        pixels = pixels[indices]

    candidates = _ranked_quantized_colors(pixels, max_colors=8)
    return _dominant_quantized_color(pixels), candidates


def _top_colors_for_mask(
    rgba: np.ndarray,
    mask: np.ndarray,
    min_pixels: int,
    skin_color: Color | None,
) -> tuple[Color | None, Color | None, list[Color], list[Color], str, str]:
    clean_mask = _erode_mask(mask)
    if int(clean_mask.sum()) < min_pixels:
        clean_mask = mask

    visible_mask = clean_mask & (rgba[:, :, 3] > 24)
    y_indices, x_indices = np.where(visible_mask)
    pixels = rgba[:, :, :3][visible_mask]
    if len(pixels) < min_pixels:
        return None, None, [], [], "unknown", "top mask below minimum pixels"

    luminance = _luminance_array(pixels)
    valid_mask = (luminance > 8) & (luminance < 248)
    if int(valid_mask.sum()) >= min_pixels:
        pixels = pixels[valid_mask]
        y_indices = y_indices[valid_mask]
        x_indices = x_indices[valid_mask]

    if len(pixels) > 30000:
        indices = np.linspace(0, len(pixels) - 1, 30000, dtype=np.int64)
        pixels = pixels[indices]
        y_indices = y_indices[indices]
        x_indices = x_indices[indices]

    x_min = int(x_indices.min())
    x_span = max(1, int(x_indices.max()) - x_min)
    y_min = int(y_indices.min())
    y_span = max(1, int(y_indices.max()) - y_min)
    normalized_x = (x_indices - x_min) / x_span
    normalized_y = (y_indices - y_min) / y_span

    center_mask = (normalized_x >= 0.34) & (normalized_x <= 0.66) & (normalized_y >= 0.08)
    outer_mask = (normalized_x <= 0.40) | (normalized_x >= 0.60) | (normalized_y <= 0.34)

    inner_pixels = pixels[center_mask]
    outer_pixels = pixels[outer_mask]

    inner_color, inner_candidates = _inner_top_color(inner_pixels, min_pixels)
    if inner_color is None:
        inner_color, inner_candidates = _dominant_color_from_pixels(pixels, min_pixels)

    outer_pixels = _remove_near_white_if_possible(outer_pixels, min_pixels)
    if skin_color is not None:
        outer_pixels = _remove_colors_close_to(outer_pixels, skin_color, min_pixels, threshold=56)

    outer_color, outer_candidates = _dominant_color_from_pixels(outer_pixels, min_pixels)
    if outer_color is None:
        fallback_pixels = _remove_near_white_if_possible(pixels, min_pixels)
        if skin_color is not None:
            fallback_pixels = _remove_colors_close_to(fallback_pixels, skin_color, min_pixels, threshold=56)
        outer_color, outer_candidates = _dominant_color_from_pixels(fallback_pixels, min_pixels)

    if outer_color is None:
        outer_color = inner_color
        outer_candidates = inner_candidates
    if inner_color is None:
        inner_color = outer_color
        inner_candidates = outer_candidates
    if outer_color is None or inner_color is None:
        return outer_color, inner_color, outer_candidates, inner_candidates, "unknown", "top colors unavailable"

    top_style, top_style_debug = _detect_top_style(
        outer_color,
        inner_color,
        normalized_x,
        normalized_y,
        min_pixels,
    )

    return outer_color, inner_color, outer_candidates, inner_candidates, top_style, top_style_debug


def _detect_top_style(
    outer_color: Color,
    inner_color: Color,
    normalized_x: np.ndarray,
    normalized_y: np.ndarray,
    min_pixels: int,
) -> tuple[str, str]:
    color_distance = _color_distance(outer_color, inner_color)
    outer_luminance = _luminance(outer_color)
    inner_luminance = _luminance(inner_color)

    sleeve_mid_mask = (
        ((normalized_x <= 0.25) | (normalized_x >= 0.75))
        & (normalized_y >= 0.34)
        & (normalized_y <= 0.58)
    )
    sleeve_low_mask = (
        ((normalized_x <= 0.25) | (normalized_x >= 0.75))
        & (normalized_y > 0.58)
        & (normalized_y <= 0.86)
    )
    sleeve_mid_count = int(sleeve_mid_mask.sum())
    sleeve_low_count = int(sleeve_low_mask.sum())
    sleeve_drop = sleeve_low_count / max(1, sleeve_mid_count)

    metrics = (
        f"outer_inner_distance={color_distance:.1f};"
        f"outer_luminance={outer_luminance:.1f};"
        f"inner_luminance={inner_luminance:.1f};"
        f"sleeve_mid_pixels={sleeve_mid_count};"
        f"sleeve_low_pixels={sleeve_low_count};"
        f"sleeve_drop={sleeve_drop:.2f}"
    )

    if color_distance >= 38:
        if outer_luminance < 90 and inner_luminance >= 128:
            return "suit", metrics + ";reason=distinct dark outer top with lighter inner shirt"
        return "jacket_open", metrics + ";reason=distinct outer top and inner shirt colors"

    if sleeve_low_count >= max(24, int(min_pixels * 1.4)) and sleeve_drop >= 1.35:
        return "long_sleeve", metrics + ";reason=strong lower side sleeve coverage"
    if sleeve_mid_count >= max(24, int(min_pixels * 1.4)) and sleeve_drop <= 0.22:
        return "short_sleeve", metrics + ";reason=single top color with upper side sleeve coverage only"
    return "plain_tshirt", metrics + ";reason=single dominant top color; sleeve evidence not strong enough"


def _inner_top_color(pixels: np.ndarray, min_pixels: int) -> tuple[Color | None, list[Color]]:
    if len(pixels) < min_pixels:
        return None, []

    candidates = _ranked_quantized_colors(pixels, max_colors=10)
    light_neutral = [
        color
        for color in candidates
        if _luminance(color) >= 145 and _saturation(color) <= 0.22
    ]
    if light_neutral:
        return light_neutral[0], candidates

    return _dominant_color_from_pixels(pixels, min_pixels)


def _dominant_color_from_pixels(pixels: np.ndarray, min_pixels: int) -> tuple[Color | None, list[Color]]:
    if len(pixels) < min_pixels:
        return None, []
    candidates = _ranked_quantized_colors(pixels, max_colors=8)
    return _dominant_quantized_color(pixels), candidates


def _remove_near_white_if_possible(pixels: np.ndarray, min_pixels: int) -> np.ndarray:
    if len(pixels) < min_pixels:
        return pixels
    keep_mask = np.array([not _is_near_white_neutral(pixel) for pixel in pixels], dtype=bool)
    if int(keep_mask.sum()) >= min_pixels:
        return pixels[keep_mask]
    return pixels


def _remove_colors_close_to(
    pixels: np.ndarray,
    color: Color,
    min_pixels: int,
    threshold: float,
) -> np.ndarray:
    if len(pixels) < min_pixels:
        return pixels
    distances = np.linalg.norm(pixels.astype(np.int16) - np.array(color, dtype=np.int16), axis=1)
    keep_mask = distances >= threshold
    if int(keep_mask.sum()) >= min_pixels:
        return pixels[keep_mask]
    return pixels


def _filter_pixels_for_part(pixels: np.ndarray, part_name: str, min_pixels: int) -> np.ndarray:
    if part_name == "skin":
        skin_mask = np.array([_is_skin_like(pixel) for pixel in pixels], dtype=bool)
        if int(skin_mask.sum()) >= min_pixels:
            return pixels[skin_mask]

    if part_name in {"top", "bottom", "shoes"}:
        non_skin_mask = np.array([not _is_skin_like(pixel) for pixel in pixels], dtype=bool)
        if int(non_skin_mask.sum()) >= min_pixels:
            pixels = pixels[non_skin_mask]

        # Remove transparent-edge shadows and pure photographic highlights, but keep valid black
        # shoes and white shirts by requiring enough alternate pixels before filtering.
        luminance = _luminance_array(pixels)
        edge_mask = (luminance > 8) & (luminance < 248)
        if int(edge_mask.sum()) >= min_pixels:
            return pixels[edge_mask]

    if part_name == "hair":
        neutral_white = np.array([_is_near_white_neutral(pixel) for pixel in pixels], dtype=bool)
        if int((~neutral_white).sum()) >= min_pixels:
            return pixels[~neutral_white]

    return pixels


def _dominant_quantized_color(pixels: np.ndarray) -> Color:
    quantized = (pixels // 16).astype(np.int16)
    buckets, inverse, counts = np.unique(quantized, axis=0, return_inverse=True, return_counts=True)
    bucket_index = int(np.argmax(counts))
    bucket_pixels = pixels[inverse == bucket_index]
    median = np.median(bucket_pixels, axis=0)
    return int(median[0]), int(median[1]), int(median[2])


def _extract_accessory_colors(
    rgba: np.ndarray,
    segmentation: np.ndarray,
    labels_to_ids: dict[str, int],
    selected: tuple[Color, ...],
) -> list[Color]:
    accessory_labels = ("bag", "hat", "scarf", "glasses", "jewelry", "belt")
    label_ids = [labels_to_ids[label] for label in accessory_labels if label in labels_to_ids]
    if not label_ids:
        return []

    mask = np.isin(segmentation, label_ids) & (rgba[:, :, 3] > 24)
    pixels = rgba[:, :, :3][mask]
    if len(pixels) < 12:
        return []

    colors: list[Color] = []
    for color in _ranked_quantized_colors(pixels, max_colors=8):
        if _luminance(color) < 18 or _luminance(color) > 242:
            continue
        if any(_color_distance(color, existing) < 44 for existing in selected + tuple(colors)):
            continue
        colors.append(color)
    return colors


def _ranked_quantized_colors(pixels: np.ndarray, max_colors: int) -> list[Color]:
    quantized = (pixels // 16).astype(np.int16)
    _, inverse, counts = np.unique(quantized, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(counts)[::-1]
    colors: list[Color] = []
    for bucket_index in order[:max_colors]:
        bucket_pixels = pixels[inverse == bucket_index]
        if len(bucket_pixels) == 0:
            continue
        median = np.median(bucket_pixels, axis=0)
        colors.append((int(median[0]), int(median[1]), int(median[2])))
    return colors


def _erode_mask(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(bool), 1, mode="constant", constant_values=False)
    output = np.ones(mask.shape, dtype=bool)
    height, width = mask.shape
    for y_offset in range(3):
        for x_offset in range(3):
            output &= padded[y_offset : y_offset + height, x_offset : x_offset + width]
    return output


def _is_skin_like(color: np.ndarray | Color) -> bool:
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


def _is_near_white_neutral(color: np.ndarray | Color) -> bool:
    red, green, blue = [int(value) for value in color]
    return _luminance((red, green, blue)) > 232 and max(red, green, blue) - min(red, green, blue) < 28


def _luminance(color: Color) -> float:
    return color[0] * 0.299 + color[1] * 0.587 + color[2] * 0.114


def _luminance_array(pixels: np.ndarray) -> np.ndarray:
    return pixels[:, 0] * 0.299 + pixels[:, 1] * 0.587 + pixels[:, 2] * 0.114


def _saturation(color: Color) -> float:
    return colorsys.rgb_to_hsv(color[0] / 255, color[1] / 255, color[2] / 255)[1]


def _color_distance(left: Color, right: Color) -> float:
    return float(sum((left[index] - right[index]) ** 2 for index in range(3)) ** 0.5)


def _hex(color: Color) -> str:
    return f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
