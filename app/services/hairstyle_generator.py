from __future__ import annotations

import random
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, UnidentifiedImageError

from app.services.human_parser import parse_human


Color = tuple[int, int, int]
RGBA = tuple[int, int, int, int]
Bounds = tuple[int, int, int, int]

HAIRSTYLE_STYLES = ("bangs", "short", "messy", "side_part", "bald", "bob", "long", "ponytail")
HAIR_TOP_OFFSET = -2


class HairstyleGenerationError(RuntimeError):
    """Raised when a hairstyle layer cannot be generated."""


@dataclass(frozen=True)
class HairstyleResult:
    style: str
    gender: str
    seed: int
    hair_layer_png: bytes
    preview_png: bytes
    head_overlay_png: bytes | None
    debug: dict[str, str] | None = None


@dataclass(frozen=True)
class HairTrace:
    hair_mask: np.ndarray
    face_mask: np.ndarray
    hair_box: Bounds
    face_box: Bounds
    debug: dict[str, str]


def generate_hairstyle_layer(
    reference_image_path: Path,
    style: str = "random",
    gender: str = "male",
    seed: int | None = None,
    hair_color: Color = (58, 36, 24),
    skin_tone: Color = (211, 137, 106),
) -> HairstyleResult:
    if not reference_image_path.exists():
        raise HairstyleGenerationError(f"Reference image not found: {reference_image_path}")

    try:
        reference = Image.open(reference_image_path).convert("RGBA")
    except OSError as exc:
        raise HairstyleGenerationError("Reference image could not be opened") from exc

    if reference.size != (96, 96):
        reference = reference.resize((96, 96), Image.Resampling.NEAREST)

    rng = random.Random(seed)
    resolved_seed = seed if seed is not None else rng.randrange(1, 2**31)
    rng.seed(resolved_seed)

    resolved_style = style
    if style == "random":
        resolved_style = rng.choices(
            ("short", "messy", "side_part", "bangs", "bob", "long", "ponytail", "bald"),
            weights=(27, 24, 20, 12, 7, 5, 2, 3),
            k=1,
        )[0]

    hair_layer = Image.new("RGBA", (96, 96), (0, 0, 0, 0))
    head_overlay = Image.new("RGBA", (96, 96), (0, 0, 0, 0)) if resolved_style == "bald" else None

    head_draw = ImageDraw.Draw(head_overlay) if head_overlay is not None else None
    palette = _hair_palette(hair_color)

    for row in range(3):
        for column in range(3):
            frame_origin = (column * 32, row * 32)
            if resolved_style == "bald":
                if head_draw is not None:
                    _draw_bald_head(head_draw, frame_origin, row, skin_tone)
                continue

            frame_layer = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
            frame_draw = ImageDraw.Draw(frame_layer)
            if resolved_style == "bangs":
                _draw_bangs(frame_draw, (0, 0), row, palette, rng)
            elif resolved_style == "short":
                _draw_short(frame_draw, (0, 0), row, palette)
            elif resolved_style == "messy":
                _draw_messy(frame_draw, (0, 0), row, palette, rng)
            elif resolved_style == "side_part":
                _draw_side_part(frame_draw, (0, 0), row, palette)
            elif resolved_style == "bob":
                _draw_bob(frame_draw, (0, 0), row, palette)
            elif resolved_style == "long":
                _draw_long(frame_draw, (0, 0), row, palette)
            elif resolved_style == "ponytail":
                _draw_ponytail(frame_draw, (0, 0), row, palette)
            else:
                raise HairstyleGenerationError(f"Unsupported hairstyle style: {resolved_style}")
            aligned_frame = _align_hair_frame_to_reference(frame_layer, reference, frame_origin)
            hair_layer.paste(aligned_frame, frame_origin, aligned_frame)

    preview = _build_preview(reference, hair_layer, head_overlay)
    return HairstyleResult(
        style=resolved_style,
        gender=gender,
        seed=resolved_seed,
        hair_layer_png=_to_png_bytes(hair_layer),
        preview_png=_to_png_bytes(preview),
        head_overlay_png=_to_png_bytes(head_overlay) if head_overlay is not None else None,
        debug={"hair_generation_method": "template"},
    )


def generate_traced_hairstyle_layer(
    reference_image_path: Path,
    input_image_bytes: bytes,
    fallback_style: str = "short",
    gender: str = "male",
    seed: int | None = None,
    hair_color: Color = (58, 36, 24),
    skin_tone: Color = (211, 137, 106),
) -> HairstyleResult:
    trace = _extract_hair_trace(input_image_bytes)
    if trace is None:
        fallback = generate_hairstyle_layer(
            reference_image_path=reference_image_path,
            style=fallback_style,
            gender=gender,
            seed=seed,
            hair_color=hair_color,
            skin_tone=skin_tone,
        )
        return HairstyleResult(
            style=fallback.style,
            gender=fallback.gender,
            seed=fallback.seed,
            hair_layer_png=fallback.hair_layer_png,
            preview_png=fallback.preview_png,
            head_overlay_png=fallback.head_overlay_png,
            debug={**(fallback.debug or {}), "hair_trace_used": "false"},
        )

    try:
        reference = Image.open(reference_image_path).convert("RGBA")
    except OSError as exc:
        raise HairstyleGenerationError("Reference image could not be opened") from exc

    if reference.size != (96, 96):
        reference = reference.resize((96, 96), Image.Resampling.NEAREST)

    rng = random.Random(seed)
    resolved_seed = seed if seed is not None else rng.randrange(1, 2**31)
    palette = _hair_palette(hair_color)
    hair_layer = Image.new("RGBA", (96, 96), (0, 0, 0, 0))

    for row in range(3):
        for column in range(3):
            frame_origin = (column * 32, row * 32)
            if row == 2:
                frame = _render_reference_back_hair_frame(reference, frame_origin, palette)
            else:
                mask = _project_trace_to_frame(trace, reference, frame_origin, row)
                frame = _render_traced_hair_frame(mask, palette, row, column)
            hair_layer.paste(frame, frame_origin, frame)

    preview = _build_preview(reference, hair_layer, None)
    return HairstyleResult(
        style=fallback_style,
        gender=gender,
        seed=resolved_seed,
        hair_layer_png=_to_png_bytes(hair_layer),
        preview_png=_to_png_bytes(preview),
        head_overlay_png=None,
        debug={
            **trace.debug,
            "hair_generation_method": "trace",
            "hair_trace_used": "true",
            "hair_trace_front_side_expanded": "true",
            "hair_back_view": "reference_universal",
        },
    )


def parse_hex_color(value: str) -> Color:
    normalized = value.strip().lstrip("#")
    return int(normalized[0:2], 16), int(normalized[2:4], 16), int(normalized[4:6], 16)


def _extract_hair_trace(input_image_bytes: bytes) -> HairTrace | None:
    try:
        image = Image.open(BytesIO(input_image_bytes)).convert("RGBA")
    except (UnidentifiedImageError, OSError) as exc:
        raise HairstyleGenerationError("Input image could not be opened for hair tracing") from exc

    parser_image = image.copy()
    parser_image.thumbnail((768, 768), Image.Resampling.LANCZOS)
    parsed_human, parser_error = parse_human(parser_image)
    if parsed_human is None:
        raise HairstyleGenerationError(f"Human parser hair tracing failed: {parser_error or 'unknown failure'}")

    labels_to_ids = parsed_human.labels_to_ids
    segmentation = parsed_human.segmentation
    hair_id = labels_to_ids.get("hair")
    face_id = labels_to_ids.get("face")
    background_id = labels_to_ids.get("background", 0)

    person_mask = segmentation != background_id
    face_mask = segmentation == face_id if face_id is not None else np.zeros(segmentation.shape, dtype=bool)
    hair_mask = segmentation == hair_id if hair_id is not None else np.zeros(segmentation.shape, dtype=bool)

    person_pixels = int(person_mask.sum())
    face_pixels = int(face_mask.sum())
    hair_pixels = int(hair_mask.sum())
    min_hair_pixels = max(16, int(person_pixels * 0.004), int(face_pixels * 0.08))
    if person_pixels < 20 or face_pixels < 8 or hair_pixels < min_hair_pixels:
        return None

    hair_box = _mask_bbox_np(hair_mask)
    face_box = _mask_bbox_np(face_mask)
    hair_width = max(1, hair_box[2] - hair_box[0] + 1)
    hair_height = max(1, hair_box[3] - hair_box[1] + 1)
    face_width = max(1, face_box[2] - face_box[0] + 1)
    face_height = max(1, face_box[3] - face_box[1] + 1)
    hair_density = hair_pixels / max(1, hair_width * hair_height)
    debug = {
        "hair_trace_pixels": str(hair_pixels),
        "hair_trace_face_pixels": str(face_pixels),
        "hair_trace_person_pixels": str(person_pixels),
        "hair_trace_density": f"{hair_density:.4f}",
        "hair_trace_hair_box": ",".join(str(value) for value in hair_box),
        "hair_trace_face_box": ",".join(str(value) for value in face_box),
        "hair_trace_width_face_ratio": f"{hair_width / face_width:.4f}",
        "hair_trace_height_face_ratio": f"{hair_height / face_height:.4f}",
    }
    return HairTrace(
        hair_mask=hair_mask,
        face_mask=face_mask,
        hair_box=hair_box,
        face_box=face_box,
        debug=debug,
    )


def _project_trace_to_frame(
    trace: HairTrace,
    reference: Image.Image,
    frame_origin: tuple[int, int],
    frame_row: int,
) -> Image.Image:
    source_mask = _trace_crop_image(trace)
    source_width, source_height = source_mask.size
    source_face_width = max(1, trace.face_box[2] - trace.face_box[0] + 1)
    source_face_height = max(1, trace.face_box[3] - trace.face_box[1] + 1)
    reference_face = _reference_face_bounds(reference, frame_origin, frame_row)
    face_x0, face_y0, face_x1, face_y1 = reference_face
    target_face_width = max(1, face_x1 - face_x0 + 1)
    target_face_height = max(1, face_y1 - face_y0 + 1)

    rel_left = _clamp_float((trace.hair_box[0] - trace.face_box[0]) / source_face_width, -0.85, 0.05)
    rel_right = _clamp_float((trace.hair_box[2] - trace.face_box[2]) / source_face_width, -0.05, 0.85)
    rel_top = _clamp_float((trace.hair_box[1] - trace.face_box[1]) / source_face_height, -1.2, 0.1)
    rel_bottom = _clamp_float((trace.hair_box[3] - trace.face_box[3]) / source_face_height, -0.2, 1.05)

    target_x0 = int(round(face_x0 + (rel_left * target_face_width)))
    target_x1 = int(round(face_x1 + (rel_right * target_face_width)))
    target_y0 = int(round(face_y0 + (rel_top * target_face_height)))
    target_y1 = int(round(face_y1 + (rel_bottom * target_face_height)))

    if frame_row == 1:
        center_x = (target_x0 + target_x1) / 2 + 1.2
        width = max(8, (target_x1 - target_x0 + 1) * 0.82)
        target_x0 = int(round(center_x - (width / 2)))
        target_x1 = int(round(center_x + (width / 2)))
    elif frame_row == 2:
        center_x = (face_x0 + face_x1) / 2
        width = max(target_x1 - target_x0 + 1, target_face_width + 6)
        target_x0 = int(round(center_x - (width / 2)))
        target_x1 = int(round(center_x + (width / 2)))
        target_y1 += 1

    max_bottom = 22 if frame_row == 2 else 21
    target_x0 = _clamp_int(target_x0, 1, 28)
    target_x1 = _clamp_int(target_x1, target_x0 + 7, 30)
    target_y0 = _clamp_int(target_y0 + HAIR_TOP_OFFSET, -3, 14)
    target_y1 = _clamp_int(target_y1 + HAIR_TOP_OFFSET, target_y0 + 5, max_bottom)

    if frame_row in {0, 1}:
        target_x0, target_y0, target_x1, target_y1 = _expand_trace_target_to_reference_footprint(
            target_x0,
            target_y0,
            target_x1,
            target_y1,
            reference,
            frame_origin,
            frame_row,
        )

    target_width = max(1, target_x1 - target_x0 + 1)
    target_height = max(1, target_y1 - target_y0 + 1)
    resized = source_mask.resize((target_width, target_height), Image.Resampling.NEAREST)
    resized = _clean_trace_mask(resized)

    if frame_row == 1:
        resized = _shape_side_trace_mask(resized)

    frame_mask = Image.new("L", (32, 32), 0)
    frame_mask.paste(resized, (target_x0, target_y0))
    return _clip_trace_mask_to_frame(frame_mask, frame_row)


def _trace_crop_image(trace: HairTrace) -> Image.Image:
    x0, y0, x1, y1 = trace.hair_box
    pad_x = max(1, int((trace.face_box[2] - trace.face_box[0] + 1) * 0.05))
    pad_y = max(1, int((trace.face_box[3] - trace.face_box[1] + 1) * 0.05))
    x0 = max(0, x0 - pad_x)
    y0 = max(0, y0 - pad_y)
    x1 = min(trace.hair_mask.shape[1] - 1, x1 + pad_x)
    y1 = min(trace.hair_mask.shape[0] - 1, y1 + pad_y)
    cropped = trace.hair_mask[y0 : y1 + 1, x0 : x1 + 1].astype(np.uint8) * 255
    return Image.fromarray(cropped, mode="L")


def _clean_trace_mask(mask: Image.Image) -> Image.Image:
    cleaned = mask.point(lambda value: 255 if value >= 96 else 0)
    if min(cleaned.size) >= 8:
        cleaned = cleaned.filter(ImageFilter.MaxFilter(3)).filter(ImageFilter.MinFilter(3))
    return cleaned.point(lambda value: 255 if value >= 128 else 0)


def _shape_side_trace_mask(mask: Image.Image) -> Image.Image:
    if mask.width <= 2:
        return mask
    cropped = mask.crop((max(0, mask.width // 5), 0, mask.width, mask.height))
    return cropped.resize(mask.size, Image.Resampling.NEAREST)


def _clip_trace_mask_to_frame(mask: Image.Image, frame_row: int) -> Image.Image:
    pixels = mask.load()
    max_y = 22 if frame_row == 2 else 21
    for y in range(mask.height):
        for x in range(mask.width):
            if y > max_y:
                pixels[x, y] = 0
    return mask


def _expand_trace_target_to_reference_footprint(
    target_x0: int,
    target_y0: int,
    target_x1: int,
    target_y1: int,
    reference: Image.Image,
    frame_origin: tuple[int, int],
    frame_row: int,
) -> Bounds:
    reference_bounds = _reference_hair_bounds(reference, frame_origin)
    if reference_bounds is None:
        return target_x0, target_y0, target_x1, target_y1

    ref_min_x, ref_min_y, ref_max_x, ref_max_y = reference_bounds
    ref_width = ref_max_x - ref_min_x + 1
    ref_height = ref_max_y - ref_min_y + 1
    current_width = target_x1 - target_x0 + 1
    current_height = target_y1 - target_y0 + 1

    width_padding = 2 if frame_row == 0 else 1
    max_width = 17 if frame_row == 0 else 16
    target_width = min(max_width, max(current_width, ref_width + width_padding))
    target_height = min(11, max(current_height, round(ref_height * 0.72)))

    ref_center_x = (ref_min_x + ref_max_x) / 2
    target_x0 = _clamp_int(round(ref_center_x - ((target_width - 1) / 2)), 1, 30 - target_width)
    target_x1 = target_x0 + target_width - 1
    target_y0 = _clamp_int(min(target_y0, ref_min_y + 1), 0, 14)
    target_y1 = _clamp_int(max(target_y1, target_y0 + target_height - 1), target_y0 + 5, 21)

    return target_x0, target_y0, target_x1, target_y1


def _render_traced_hair_frame(
    mask: Image.Image,
    palette: dict[str, RGBA],
    frame_row: int,
    frame_column: int,
) -> Image.Image:
    alpha = np.array(mask, dtype=np.uint8) >= 128
    frame = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    if not np.any(alpha):
        return frame

    pixels = frame.load()
    y_indices, x_indices = np.where(alpha)
    y_min = int(y_indices.min())
    y_max = int(y_indices.max())
    x_center = float(x_indices.mean())
    for y, x in zip(y_indices, x_indices, strict=False):
        edge = _is_trace_edge(alpha, int(x), int(y))
        vertical = (int(y) - y_min) / max(1, y_max - y_min)
        side_distance = abs(int(x) - x_center) / 12
        if edge:
            color = palette["outline"]
        elif vertical > 0.72 or side_distance > 0.62:
            color = palette["shadow"]
        elif vertical < 0.42 and int(x) < x_center + (1 if frame_row == 1 else 0):
            color = palette["light"]
        else:
            color = palette["base"]
        pixels[int(x), int(y)] = color

    _add_trace_texture(frame, alpha, palette, frame_row, frame_column)
    return frame


def _add_trace_texture(
    frame: Image.Image,
    alpha: np.ndarray,
    palette: dict[str, RGBA],
    frame_row: int,
    frame_column: int,
) -> None:
    pixels = frame.load()
    y_indices, x_indices = np.where(alpha)
    if len(x_indices) < 18:
        return
    x_min = int(x_indices.min())
    x_max = int(x_indices.max())
    y_min = int(y_indices.min())
    y_max = int(y_indices.max())
    for offset in range(0, 3):
        x = x_min + 3 + offset * max(2, (x_max - x_min) // 4)
        if frame_row == 1:
            x = x_max - 2 - offset * max(2, (x_max - x_min) // 5)
        for y in range(y_min + 2 + offset, min(y_max, y_min + 9 + offset)):
            if 0 <= x < 32 and 0 <= y < 32 and alpha[y, x] and not _is_trace_edge(alpha, x, y):
                pixels[x, y] = palette["shadow" if offset % 2 else "light"]
                if frame_column == 1 and x + 1 <= x_max and alpha[y, x + 1]:
                    pixels[x + 1, y] = palette["shadow"]


def _render_reference_back_hair_frame(
    reference: Image.Image,
    frame_origin: tuple[int, int],
    palette: dict[str, RGBA],
) -> Image.Image:
    frame = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    reference_pixels = reference.load()
    output_pixels = frame.load()
    ox, oy = frame_origin
    hair_pixels = 0
    for local_y in range(17):
        for local_x in range(4, 28):
            red, green, blue, alpha = reference_pixels[ox + local_x, oy + local_y]
            if alpha < 32:
                continue
            color = (red, green, blue)
            if not _is_reference_hair_anchor_pixel(local_x, local_y, color):
                continue
            output_pixels[local_x, local_y] = _palette_color_for_reference_hair_pixel(color, palette)
            hair_pixels += 1

    if hair_pixels < 18:
        draw = ImageDraw.Draw(frame)
        _draw_short(draw, (0, 0), 2, palette)
    return frame


def _palette_color_for_reference_hair_pixel(color: Color, palette: dict[str, RGBA]) -> RGBA:
    luminance = _color_luminance(color)
    if luminance < 28:
        return palette["outline"]
    if luminance < 58:
        return palette["shadow"]
    if luminance > 116:
        return palette["light"]
    return palette["base"]


def _color_luminance(color: Color) -> float:
    red, green, blue = color
    return red * 0.299 + green * 0.587 + blue * 0.114


def _is_trace_edge(mask: np.ndarray, x: int, y: int) -> bool:
    height, width = mask.shape
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            nx = x + dx
            ny = y + dy
            if nx < 0 or ny < 0 or nx >= width or ny >= height or not mask[ny, nx]:
                return True
    return False


def _reference_face_bounds(reference: Image.Image, frame_origin: tuple[int, int], frame_row: int) -> Bounds:
    ox, oy = frame_origin
    pixels = reference.load()
    anchors: list[tuple[int, int]] = []
    for local_y in range(4, 18):
        for local_x in range(5, 28):
            red, green, blue, alpha = pixels[ox + local_x, oy + local_y]
            if alpha >= 32 and _is_reference_face_pixel(local_x, local_y, frame_row, (red, green, blue)):
                anchors.append((local_x, local_y))
    if anchors:
        return _point_bounds(anchors)
    if frame_row == 1:
        return (8, 7, 23, 16)
    if frame_row == 2:
        return (8, 8, 24, 16)
    return (9, 8, 23, 16)


def _mask_bbox_np(mask: np.ndarray) -> Bounds:
    y_indices, x_indices = np.where(mask)
    if len(x_indices) == 0 or len(y_indices) == 0:
        return (0, 0, mask.shape[1] - 1, mask.shape[0] - 1)
    return int(x_indices.min()), int(y_indices.min()), int(x_indices.max()), int(y_indices.max())


def _hair_palette(color: Color) -> dict[str, RGBA]:
    return {
        "outline": (*_shade(color, 0.34), 255),
        "shadow": (*_shade(color, 0.64), 255),
        "base": (*color, 255),
        "light": (*_shade(color, 1.22), 255),
    }


def _draw_short(draw: ImageDraw.ImageDraw, origin: tuple[int, int], frame_row: int, palette: dict[str, RGBA]) -> None:
    ox, oy = origin
    if frame_row == 1:
        _draw_spans(draw, ox, oy, palette["outline"], [(5, 10, 19), (6, 7, 22), (7, 6, 23), (8, 5, 23)])
        _draw_spans(draw, ox, oy, palette["base"], [(6, 10, 19), (7, 8, 21), (8, 7, 22), (9, 7, 21), (10, 8, 19)])
        _draw_spans(draw, ox, oy, palette["shadow"], [(9, 5, 7), (10, 5, 8), (11, 6, 9), (12, 7, 9)])
        _draw_spans(draw, ox, oy, palette["light"], [(7, 14, 19), (8, 13, 20)])
        return

    if frame_row == 2:
        _draw_spans(draw, ox, oy, palette["outline"], [(4, 11, 21), (5, 8, 24), (6, 7, 25), (7, 6, 26), (8, 6, 26)])
        _draw_spans(
            draw,
            ox,
            oy,
            palette["base"],
            [(5, 11, 21), (6, 9, 23), (7, 8, 24), (8, 8, 24), (9, 8, 24), (10, 9, 23), (11, 10, 22)],
        )
        _draw_spans(draw, ox, oy, palette["shadow"], [(12, 9, 23), (13, 10, 22), (14, 12, 20)])
        _draw_spans(draw, ox, oy, palette["light"], [(7, 13, 20), (8, 12, 21)])
        return

    _draw_spans(draw, ox, oy, palette["outline"], [(4, 12, 20), (5, 9, 23), (6, 8, 24), (7, 7, 24)])
    _draw_spans(draw, ox, oy, palette["base"], [(5, 12, 20), (6, 10, 22), (7, 9, 23), (8, 9, 23), (9, 9, 22)])
    _draw_spans(draw, ox, oy, palette["shadow"], [(10, 8, 11), (10, 21, 23), (11, 8, 10), (11, 22, 23)])
    _draw_spans(draw, ox, oy, palette["light"], [(7, 13, 19), (8, 12, 20)])


def _draw_bangs(
    draw: ImageDraw.ImageDraw,
    origin: tuple[int, int],
    frame_row: int,
    palette: dict[str, RGBA],
    rng: random.Random,
) -> None:
    _draw_short(draw, origin, frame_row, palette)
    ox, oy = origin
    if frame_row == 2:
        _draw_spans(draw, ox, oy, palette["shadow"], [(13, 8, 24), (14, 9, 23), (15, 11, 21)])
        return

    fringe = [(10, 9, 13), (11, 9, 12), (12, 10, 12), (10, 15, 18), (11, 16, 18), (10, 20, 23), (11, 20, 22)]
    if rng.random() > 0.5:
        fringe.append((12, 21, 22))
    _draw_spans(draw, ox, oy, palette["shadow"], fringe)
    _draw_spans(draw, ox, oy, palette["outline"], [(13, 10, 11), (13, 21, 22)])


def _draw_messy(
    draw: ImageDraw.ImageDraw,
    origin: tuple[int, int],
    frame_row: int,
    palette: dict[str, RGBA],
    rng: random.Random,
) -> None:
    _draw_short(draw, origin, frame_row, palette)
    ox, oy = origin
    tufts = [(10, 3, 11, 4), (14, 2, 15, 4), (19, 3, 20, 4), (22, 5, 23, 6)]
    if frame_row == 1:
        tufts = [(8, 4, 9, 5), (13, 2, 14, 4), (19, 3, 20, 5)]
    elif frame_row == 2:
        tufts = [(10, 3, 11, 4), (15, 2, 16, 4), (21, 3, 22, 5), (24, 5, 25, 6)]

    for x0, y0, x1, y1 in tufts:
        offset = rng.choice((-1, 0, 1))
        draw.rectangle((ox + x0 + offset, oy + y0, ox + x1 + offset, oy + y1), fill=palette["outline"])
        draw.point((ox + x0 + offset, oy + y1 + 1), fill=palette["base"])

    if frame_row != 2:
        _draw_spans(draw, ox, oy, palette["shadow"], [(10, 9, 11), (11, 9, 11), (10, 21, 23), (11, 21, 22)])


def _draw_side_part(draw: ImageDraw.ImageDraw, origin: tuple[int, int], frame_row: int, palette: dict[str, RGBA]) -> None:
    _draw_short(draw, origin, frame_row, palette)
    ox, oy = origin
    if frame_row == 2:
        _draw_spans(draw, ox, oy, palette["shadow"], [(7, 10, 12), (8, 9, 13), (9, 8, 14)])
        return

    _draw_spans(draw, ox, oy, palette["light"], [(7, 12, 18), (8, 11, 20), (9, 10, 21)])
    _draw_spans(draw, ox, oy, palette["shadow"], [(9, 20, 23), (10, 19, 23), (11, 18, 22), (12, 19, 21)])
    _draw_spans(draw, ox, oy, palette["outline"], [(6, 13, 14), (7, 14, 14), (8, 15, 15)])


def _draw_bob(draw: ImageDraw.ImageDraw, origin: tuple[int, int], frame_row: int, palette: dict[str, RGBA]) -> None:
    _draw_short(draw, origin, frame_row, palette)
    ox, oy = origin
    if frame_row == 1:
        _draw_spans(draw, ox, oy, palette["outline"], [(9, 5, 8), (10, 5, 9), (11, 5, 10), (12, 6, 10), (13, 7, 10), (14, 8, 10), (15, 8, 10)])
        _draw_spans(draw, ox, oy, palette["base"], [(10, 6, 9), (11, 6, 10), (12, 7, 10), (13, 8, 10), (14, 8, 9)])
        _draw_spans(draw, ox, oy, palette["shadow"], [(15, 8, 9), (16, 9, 10), (17, 9, 10)])
        return
    if frame_row == 2:
        _draw_spans(
            draw,
            ox,
            oy,
            palette["outline"],
            [(9, 7, 25), (10, 7, 25), (11, 7, 25), (12, 8, 24), (13, 8, 24), (14, 9, 23), (15, 10, 22)],
        )
        _draw_spans(draw, ox, oy, palette["base"], [(9, 9, 23), (10, 8, 24), (11, 8, 24), (12, 9, 23), (13, 9, 23), (14, 10, 22)])
        _draw_spans(draw, ox, oy, palette["shadow"], [(15, 10, 22), (16, 11, 21), (17, 12, 20)])
        return

    _draw_spans(draw, ox, oy, palette["outline"], [(9, 7, 10), (9, 23, 25), (10, 7, 10), (10, 23, 25), (11, 8, 10), (11, 22, 24), (12, 8, 10), (12, 22, 24), (13, 9, 10), (13, 22, 23)])
    _draw_spans(draw, ox, oy, palette["base"], [(10, 8, 10), (10, 22, 24), (11, 8, 10), (11, 22, 24), (12, 9, 10), (12, 22, 23)])
    _draw_spans(draw, ox, oy, palette["shadow"], [(14, 9, 10), (14, 22, 23), (15, 10, 10), (15, 22, 22)])


def _draw_long(draw: ImageDraw.ImageDraw, origin: tuple[int, int], frame_row: int, palette: dict[str, RGBA]) -> None:
    _draw_bob(draw, origin, frame_row, palette)
    ox, oy = origin
    if frame_row == 1:
        _draw_spans(draw, ox, oy, palette["outline"], [(16, 7, 11), (17, 7, 12), (18, 8, 12), (19, 8, 13), (20, 9, 13), (21, 10, 13)])
        _draw_spans(draw, ox, oy, palette["base"], [(16, 8, 11), (17, 8, 12), (18, 9, 12), (19, 9, 13), (20, 10, 13)])
        _draw_spans(draw, ox, oy, palette["shadow"], [(21, 11, 13), (22, 11, 12)])
        return
    if frame_row == 2:
        _draw_spans(draw, ox, oy, palette["outline"], [(16, 8, 24), (17, 8, 24), (18, 9, 23), (19, 9, 23), (20, 10, 22), (21, 11, 21)])
        _draw_spans(draw, ox, oy, palette["base"], [(16, 10, 22), (17, 10, 22), (18, 10, 22), (19, 11, 21), (20, 12, 20)])
        _draw_spans(draw, ox, oy, palette["shadow"], [(21, 12, 20), (22, 13, 19)])
        return

    _draw_spans(draw, ox, oy, palette["outline"], [(14, 7, 10), (14, 23, 25), (15, 7, 10), (15, 22, 25), (16, 8, 10), (16, 22, 24), (17, 8, 10), (17, 22, 24), (18, 9, 10), (18, 22, 23), (19, 9, 10), (19, 22, 23)])
    _draw_spans(draw, ox, oy, palette["base"], [(14, 8, 10), (14, 22, 24), (15, 8, 10), (15, 22, 24), (16, 9, 10), (16, 22, 23), (17, 9, 10), (17, 22, 23), (18, 10, 10), (18, 22, 22)])
    _draw_spans(draw, ox, oy, palette["shadow"], [(19, 10, 10), (19, 22, 22), (20, 10, 11), (20, 21, 22)])


def _draw_ponytail(draw: ImageDraw.ImageDraw, origin: tuple[int, int], frame_row: int, palette: dict[str, RGBA]) -> None:
    _draw_side_part(draw, origin, frame_row, palette)
    ox, oy = origin
    if frame_row == 1:
        _draw_spans(draw, ox, oy, palette["outline"], [(12, 4, 7), (13, 3, 8), (14, 3, 9), (15, 4, 9), (16, 5, 10), (17, 6, 10), (18, 7, 11), (19, 8, 11)])
        _draw_spans(draw, ox, oy, palette["base"], [(13, 4, 8), (14, 4, 8), (15, 5, 9), (16, 6, 9), (17, 7, 10), (18, 8, 10)])
        _draw_spans(draw, ox, oy, palette["light"], [(14, 5, 7), (15, 6, 8)])
        return
    if frame_row == 2:
        _draw_spans(draw, ox, oy, palette["outline"], [(11, 23, 27), (12, 23, 28), (13, 24, 28), (14, 24, 29), (15, 25, 29), (16, 26, 29)])
        _draw_spans(draw, ox, oy, palette["base"], [(12, 24, 27), (13, 24, 28), (14, 25, 28), (15, 26, 28)])
        _draw_spans(draw, ox, oy, palette["shadow"], [(16, 27, 28), (17, 27, 28)])
        return

    _draw_spans(draw, ox, oy, palette["outline"], [(11, 23, 27), (12, 23, 28), (13, 24, 28), (14, 24, 29), (15, 25, 29), (16, 26, 29)])
    _draw_spans(draw, ox, oy, palette["base"], [(12, 24, 27), (13, 24, 28), (14, 25, 28), (15, 26, 28)])
    _draw_spans(draw, ox, oy, palette["shadow"], [(16, 27, 28), (17, 27, 28)])


def _draw_bald_head(
    draw: ImageDraw.ImageDraw,
    origin: tuple[int, int],
    frame_row: int,
    skin_tone: Color,
) -> None:
    ox, oy = origin
    outline = (*_shade(skin_tone, 0.38), 255)
    shadow = (*_shade(skin_tone, 0.78), 255)
    base = (*skin_tone, 255)
    light = (*_shade(skin_tone, 1.1), 255)
    if frame_row == 1:
        _draw_spans(draw, ox, oy, outline, [(5, 10, 19), (6, 8, 22), (7, 7, 23), (8, 6, 23)])
        _draw_spans(draw, ox, oy, base, [(6, 10, 19), (7, 9, 21), (8, 8, 22), (9, 8, 21), (10, 8, 20), (11, 9, 20)])
        _draw_spans(draw, ox, oy, shadow, [(10, 6, 8), (11, 6, 9), (12, 7, 9)])
        _draw_spans(draw, ox, oy, light, [(7, 14, 19), (8, 13, 20)])
    elif frame_row == 2:
        _draw_spans(draw, ox, oy, outline, [(5, 11, 21), (6, 8, 24), (7, 7, 25), (8, 6, 26)])
        _draw_spans(draw, ox, oy, base, [(6, 11, 21), (7, 9, 23), (8, 8, 24), (9, 8, 24), (10, 9, 23), (11, 10, 22), (12, 11, 21)])
        _draw_spans(draw, ox, oy, shadow, [(13, 10, 22), (14, 12, 20)])
    else:
        _draw_spans(draw, ox, oy, outline, [(5, 12, 20), (6, 9, 23), (7, 8, 24), (8, 7, 24)])
        _draw_spans(draw, ox, oy, base, [(6, 12, 20), (7, 10, 22), (8, 9, 23), (9, 9, 23), (10, 9, 22), (11, 10, 21)])
        _draw_spans(draw, ox, oy, shadow, [(10, 8, 10), (11, 8, 10), (10, 22, 23), (11, 22, 23)])
        _draw_spans(draw, ox, oy, light, [(7, 13, 19), (8, 12, 20)])


def _draw_spans(
    draw: ImageDraw.ImageDraw,
    ox: int,
    oy: int,
    color: RGBA,
    spans: list[tuple[int, int, int]],
) -> None:
    for y, x0, x1 in spans:
        draw.line((ox + x0, oy + y, ox + x1, oy + y), fill=color)


def _align_hair_frame_to_reference(
    hair_frame: Image.Image,
    reference: Image.Image,
    frame_origin: tuple[int, int],
) -> Image.Image:
    reference_bounds = _reference_hair_bounds(reference, frame_origin)
    hair_bounds = _alpha_bounds(hair_frame)
    if reference_bounds is None or hair_bounds is None:
        return hair_frame

    ref_min_x, ref_min_y, ref_max_x, _ = reference_bounds
    hair_min_x, hair_min_y, hair_max_x, hair_max_y = hair_bounds
    ref_width = ref_max_x - ref_min_x + 1
    hair_width = hair_max_x - hair_min_x + 1
    hair_height = hair_max_y - hair_min_y + 1
    crop = hair_frame.crop((hair_min_x, hair_min_y, hair_max_x + 1, hair_max_y + 1))
    target_width = max(1, ref_width)
    if hair_width != target_width:
        crop = crop.resize((target_width, hair_height), Image.Resampling.NEAREST)

    ref_center_x = (ref_min_x + ref_max_x) / 2
    target_x = _clamp_int(round(ref_center_x - ((target_width - 1) / 2)), 0, 32 - target_width)
    target_y = _clamp_int(ref_min_y + HAIR_TOP_OFFSET, -4, 32 - hair_height)

    aligned = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    aligned.alpha_composite(crop, (target_x, target_y))
    return aligned


def _reference_hair_bounds(reference: Image.Image, frame_origin: tuple[int, int]) -> Bounds | None:
    ox, oy = frame_origin
    pixels = reference.load()
    anchors: list[tuple[int, int]] = []
    for local_y in range(17):
        for local_x in range(4, 28):
            red, green, blue, alpha = pixels[ox + local_x, oy + local_y]
            if alpha < 32:
                continue
            if _is_reference_hair_anchor_pixel(local_x, local_y, (red, green, blue)):
                anchors.append((local_x, local_y))
    if not anchors:
        return None
    return _point_bounds(anchors)


def _alpha_bounds(image: Image.Image) -> Bounds | None:
    pixels = image.load()
    anchors: list[tuple[int, int]] = []
    for y in range(image.height):
        for x in range(image.width):
            if pixels[x, y][3] >= 32:
                anchors.append((x, y))
    if not anchors:
        return None
    return _point_bounds(anchors)


def _point_bounds(points: list[tuple[int, int]]) -> Bounds:
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    return min(xs), min(ys), max(xs), max(ys)


def _is_reference_hair_anchor_pixel(local_x: int, local_y: int, color: Color) -> bool:
    if local_y > 16 or _is_skin_like(color):
        return False
    red, green, blue = color
    luminance = red * 0.299 + green * 0.587 + blue * 0.114
    if luminance < 48 and local_y <= 14:
        return True
    hue, saturation, value = _rgb_to_hsv(color)
    degrees = hue * 360
    return (degrees <= 50 or degrees >= 330) and saturation >= 0.22 and 0.1 <= value <= 0.84


def _build_preview(reference: Image.Image, hair_layer: Image.Image, head_overlay: Image.Image | None) -> Image.Image:
    preview = _clear_reference_hair(reference)
    if head_overlay is not None:
        preview.alpha_composite(head_overlay)
    _alpha_composite_hair_layer(preview, hair_layer, reference)
    return preview


def _clear_reference_hair(reference: Image.Image) -> Image.Image:
    output = reference.copy()
    pixels = output.load()
    for y in range(output.height):
        for x in range(output.width):
            red, green, blue, alpha = pixels[x, y]
            if alpha < 32:
                continue
            local_y = y % 32
            local_x = x % 32
            frame_row = y // 32
            if _is_reference_face_feature_pixel(local_x, local_y, frame_row, (red, green, blue)):
                continue
            if local_y <= 16 and not _is_reference_face_pixel(local_x, local_y, frame_row, (red, green, blue)):
                pixels[x, y] = (0, 0, 0, 0)
    return output


def _alpha_composite_hair_layer(base: Image.Image, hair_layer: Image.Image, reference: Image.Image) -> None:
    base_pixels = base.load()
    hair_pixels = hair_layer.load()
    reference_pixels = reference.load()
    for y in range(base.height):
        for x in range(base.width):
            red, green, blue, alpha = hair_pixels[x, y]
            if alpha < 32:
                continue
            ref_red, ref_green, ref_blue, ref_alpha = reference_pixels[x, y]
            if ref_alpha >= 32 and _is_reference_hair_overlay_protected_pixel(
                x % 32,
                y % 32,
                y // 32,
                (ref_red, ref_green, ref_blue),
            ):
                continue
            base_pixels[x, y] = (red, green, blue, alpha)


def _is_reference_face_pixel(local_x: int, local_y: int, frame_row: int, color: Color) -> bool:
    if frame_row == 2:
        return False
    if not (8 <= local_y <= 15 and 9 <= local_x <= 23):
        return False
    return _is_skin_like(color)


def _is_reference_face_feature_pixel(local_x: int, local_y: int, frame_row: int, color: Color) -> bool:
    if frame_row == 2:
        return False
    if not (10 <= local_y <= 16 and 10 <= local_x <= 23):
        return False
    if _is_skin_like(color):
        return False
    red, green, blue = color
    return red + green + blue < 190


def _is_reference_hair_overlay_protected_pixel(
    local_x: int,
    local_y: int,
    frame_row: int,
    color: Color,
) -> bool:
    if _is_reference_face_feature_pixel(local_x, local_y, frame_row, color):
        return True
    if frame_row != 2 and _is_skin_like(color) and 8 <= local_y <= 16 and 9 <= local_x <= 23:
        return True
    return False


def _is_skin_like(color: Color) -> bool:
    red, green, blue = color
    if red < 95 or green < 55 or blue < 25:
        return False
    if red < green * 0.92 or red < blue * 1.08:
        return False
    hue, saturation, value = _rgb_to_hsv(color)
    return (hue <= 0.16 or hue >= 0.93) and 0.14 <= saturation <= 0.74 and value >= 0.32


def _shade(color: Color, factor: float) -> Color:
    if factor <= 1:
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


def _rgb_to_hsv(color: Color) -> tuple[float, float, float]:
    red, green, blue = [channel / 255 for channel in color]
    max_channel = max(red, green, blue)
    min_channel = min(red, green, blue)
    delta = max_channel - min_channel
    if delta == 0:
        hue = 0.0
    elif max_channel == red:
        hue = (((green - blue) / delta) % 6) / 6
    elif max_channel == green:
        hue = (((blue - red) / delta) + 2) / 6
    else:
        hue = (((red - green) / delta) + 4) / 6
    saturation = 0.0 if max_channel == 0 else delta / max_channel
    return hue, saturation, max_channel


def _clamp(value: float) -> int:
    return max(0, min(255, int(round(value))))


def _clamp_int(value: int, minimum: int, maximum: int) -> int:
    return max(minimum, min(maximum, value))


def _clamp_float(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _to_png_bytes(image: Image.Image) -> bytes:
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue()
