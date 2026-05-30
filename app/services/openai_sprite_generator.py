from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.services.image_analyzer import CharacterProfile


class OpenAISpriteGenerationError(RuntimeError):
    """Raised when OpenAI image generation fails."""


@dataclass(frozen=True)
class OpenAISpriteResult:
    image_bytes: bytes
    prompt: str
    model: str
    quality: str
    size: str
    debug: dict[str, str]


async def generate_openai_sprite_sheet(
    input_image_bytes: bytes,
    input_content_type: str,
    reference_image_path: Path,
    character_profile: CharacterProfile,
    api_key: str,
    model: str,
    size: str,
    quality: str,
    frame_size: int,
    columns: int,
    rows: int,
    style_reference_path: Path | None = None,
    extra_prompt: str | None = None,
    timeout_seconds: int = 120,
) -> OpenAISpriteResult:
    prompt = build_openai_sprite_prompt(
        character_profile=character_profile,
        frame_size=frame_size,
        columns=columns,
        rows=rows,
        has_style_reference=style_reference_path is not None,
        extra_prompt=extra_prompt,
    )
    response = await _request_image_edit(
        input_image_bytes=input_image_bytes,
        input_content_type=input_content_type,
        reference_image_path=reference_image_path,
        style_reference_path=style_reference_path,
        api_key=api_key,
        model=model,
        size=size,
        quality=quality,
        prompt=prompt,
        timeout_seconds=timeout_seconds,
    )
    image_bytes = await _image_bytes_from_response(response, api_key=api_key, timeout_seconds=timeout_seconds)
    _assert_openable_image(image_bytes)
    return OpenAISpriteResult(
        image_bytes=image_bytes,
        prompt=prompt,
        model=model,
        quality=quality,
        size=size,
        debug={
            "openai_endpoint": "images.edits",
            "openai_response_keys": ",".join(sorted(response.keys())),
            "style_reference_used": "true" if style_reference_path is not None else "false",
        },
    )


def build_openai_sprite_prompt(
    character_profile: CharacterProfile,
    frame_size: int,
    columns: int,
    rows: int,
    has_style_reference: bool,
    extra_prompt: str | None = None,
) -> str:
    style_reference_text = (
        "A third image is provided as a visual quality/style example. Use it only for pixel-art detail density, "
        "line confidence, and readable facial/accessory detail; do not copy its character identity, pose layout, "
        "background, or canvas shape."
        if has_style_reference
        else "No separate detailed style example is provided."
    )
    extra = f"\nAdditional user guidance: {extra_prompt.strip()}" if extra_prompt else ""
    return (
        "Create exactly one game-ready pixel-art RPG character sprite sheet from the provided images. "
        "This is a strict spritesheet layout task, not a character concept sheet.\n\n"
        "Input image roles:\n"
        "- Image 1 is the source person. Preserve this person's hairstyle, face impression, skin tone, clothing "
        "type, clothing colors, shoes, and visible accessories.\n"
        "- Image 2 is reference-character.png. Use it for the REQUIRED pose layout, 3x3 frame structure, body "
        "proportions, and animation timing only.\n"
        f"- {style_reference_text}\n\n"
        "Hard canvas contract:\n"
        f"- The logical sheet is exactly {columns} columns by {rows} rows.\n"
        f"- There must be exactly {columns * rows} full-body character frames. Not 6, not 8, not 10, exactly 9.\n"
        f"- Each logical frame is exactly {frame_size}x{frame_size} pixels.\n"
        f"- The final logical sheet is exactly {frame_size * columns}x{frame_size * rows} pixels.\n"
        "- If rendering at higher resolution, reserve equal-sized cells in a 3x3 grid. For example, a 1024x1024 "
        "render should still visibly contain 3 columns and 3 rows of character frames with one frame per cell.\n"
        "- No margins, no labels, no text, no frame numbers, no grid lines, no duplicate extra frames.\n"
        "- Transparent background only. No scene background, no vignette, no gradient, no floor shadow, no glow.\n"
        "- Do not leave any grid cell empty. Do not create a 3x2 sheet.\n\n"
        "Required frame layout:\n"
        "Top row: front_idle, front_walk_left, front_walk_right.\n"
        "Middle row: right_idle, right_walk_right, right_walk_left.\n"
        "Bottom row: back_idle, back_walk_left, back_walk_right.\n\n"
        "View rules:\n"
        "- Top row frames must show front-facing face and front torso.\n"
        "- Middle row frames must show right-facing side profile.\n"
        "- Bottom row frames must show the back of the head and back torso only.\n"
        "- The bottom row must not contain side views or front faces.\n\n"
        "Alignment rules:\n"
        "- Every character must be centered inside its own frame.\n"
        "- Feet must share a consistent baseline in all frames.\n"
        "- Keep character height and head size consistent across all 9 frames.\n"
        "- Keep clothing regions separate: hair stays on head, skin stays face/hands/arms, shirt stays torso, "
        "pants stay below waist, shoes stay feet.\n\n"
        "Detected character contract:\n"
        f"- {character_profile.description}\n"
        f"- Exact hair color target: {_hex(character_profile.hair_color)}.\n"
        f"- Exact skin tone target: {_hex(character_profile.skin_tone)}.\n"
        f"- Exact outer/top color target: {_hex(character_profile.top_color)}.\n"
        f"- Exact inner-shirt color target: {_hex(character_profile.inner_top_color)}.\n"
        f"- Shirt style: {character_profile.top_style}.\n"
        f"- Exact pants/bottom color target: {_hex(character_profile.bottom_color)}.\n"
        f"- Exact shoe color target: {_hex(character_profile.shoes_color)}.\n\n"
        "Output style:\n"
        "- Crisp pixel art with readable face, hair, clothing, and accessories.\n"
        "- Use a limited pixel-art palette with hard edges. Avoid smooth painterly gradients.\n"
        "- Make the sheet suitable for Phaser.js spritesheet loading with frameWidth=32 and frameHeight=32."
        f"{extra}"
    )


async def _request_image_edit(
    input_image_bytes: bytes,
    input_content_type: str,
    reference_image_path: Path,
    style_reference_path: Path | None,
    api_key: str,
    model: str,
    size: str,
    quality: str,
    prompt: str,
    timeout_seconds: int,
) -> dict[str, Any]:
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - dependency is declared for runtime installs.
        raise OpenAISpriteGenerationError("httpx is not installed") from exc

    files = [
        ("image[]", ("source-character.png", input_image_bytes, input_content_type or "image/png")),
        ("image[]", (reference_image_path.name, reference_image_path.read_bytes(), "image/png")),
    ]
    if style_reference_path is not None:
        style_bytes, style_content_type = _style_reference_upload(style_reference_path)
        files.append(
            (
                "image[]",
                (
                    "style-detail-reference.png",
                    style_bytes,
                    style_content_type,
                ),
            )
        )

    data = {
        "model": model,
        "prompt": prompt,
        "n": "1",
        "size": size,
        "quality": quality,
        "background": "transparent",
        "output_format": "png",
    }
    headers = {"Authorization": f"Bearer {api_key}"}

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            response = await client.post(
                "https://api.openai.com/v1/images/edits",
                headers=headers,
                data=data,
                files=files,
            )
    except httpx.HTTPError as exc:
        raise OpenAISpriteGenerationError("OpenAI image request failed") from exc

    if response.status_code >= 400:
        raise OpenAISpriteGenerationError(_openai_error_message(response))

    try:
        payload = response.json()
    except json.JSONDecodeError as exc:
        raise OpenAISpriteGenerationError("OpenAI image response was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise OpenAISpriteGenerationError("OpenAI image response had an unexpected shape")
    return payload


async def _image_bytes_from_response(
    response: dict[str, Any],
    api_key: str,
    timeout_seconds: int,
) -> bytes:
    data = response.get("data")
    if not isinstance(data, list) or not data:
        raise OpenAISpriteGenerationError("OpenAI image response did not include image data")

    first = data[0]
    if not isinstance(first, dict):
        raise OpenAISpriteGenerationError("OpenAI image response item had an unexpected shape")

    b64_json = first.get("b64_json")
    if isinstance(b64_json, str) and b64_json:
        try:
            return base64.b64decode(b64_json)
        except ValueError as exc:
            raise OpenAISpriteGenerationError("OpenAI returned invalid base64 image data") from exc

    url = first.get("url")
    if isinstance(url, str) and url:
        return await _download_openai_image_url(url, api_key=api_key, timeout_seconds=timeout_seconds)

    raise OpenAISpriteGenerationError("OpenAI image response did not include b64_json or url")


async def _download_openai_image_url(url: str, api_key: str, timeout_seconds: int) -> bytes:
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - dependency is declared for runtime installs.
        raise OpenAISpriteGenerationError("httpx is not installed") from exc

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True) as client:
            response = await client.get(url, headers={"Authorization": f"Bearer {api_key}"})
    except httpx.HTTPError as exc:
        raise OpenAISpriteGenerationError("OpenAI image URL download failed") from exc
    if response.status_code >= 400:
        raise OpenAISpriteGenerationError(f"OpenAI image URL download failed with HTTP {response.status_code}")
    return response.content


def _openai_error_message(response: Any) -> str:
    try:
        payload = response.json()
    except json.JSONDecodeError:
        return f"OpenAI image request failed with HTTP {response.status_code}"

    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message:
                return f"OpenAI image request failed: {message}"
    return f"OpenAI image request failed with HTTP {response.status_code}"


def _assert_openable_image(image_bytes: bytes) -> None:
    from io import BytesIO

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()
    except OSError as exc:
        raise OpenAISpriteGenerationError("OpenAI returned data that was not a valid image") from exc


def _content_type_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"


def _style_reference_upload(path: Path) -> tuple[bytes, str]:
    try:
        image = Image.open(path).convert("RGBA")
    except OSError:
        return path.read_bytes(), _content_type_for_path(path)

    crop_box = _first_foreground_component_box(image)
    if crop_box is not None:
        image = image.crop(crop_box)
    image.thumbnail((512, 512), Image.Resampling.NEAREST)

    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    return output.getvalue(), "image/png"


def _first_foreground_component_box(image: Image.Image) -> tuple[int, int, int, int] | None:
    rgba = np.array(image, dtype=np.uint8)
    if rgba.size == 0:
        return None

    height, width, _ = rgba.shape
    corners = np.array(
        [
            rgba[0, 0, :3],
            rgba[0, width - 1, :3],
            rgba[height - 1, 0, :3],
            rgba[height - 1, width - 1, :3],
        ],
        dtype=np.int16,
    )
    background = np.median(corners, axis=0)
    distances = np.linalg.norm(rgba[:, :, :3].astype(np.int16) - background, axis=2)
    foreground = (rgba[:, :, 3] > 24) & (distances > 32)
    if int(foreground.sum()) < 64:
        return None

    components = _component_boxes(foreground, min_area=max(64, int(width * height * 0.002)))
    if not components:
        return None

    _, x_min, y_min, x_max, y_max = min(components, key=lambda box: (box[2], box[1]))
    padding = max(8, min(width, height) // 80)
    return (
        max(0, x_min - padding),
        max(0, y_min - padding),
        min(width, x_max + padding + 1),
        min(height, y_max + padding + 1),
    )


def _component_boxes(mask: np.ndarray, min_area: int) -> list[tuple[int, int, int, int, int]]:
    height, width = mask.shape
    visited = np.zeros(mask.shape, dtype=bool)
    boxes: list[tuple[int, int, int, int, int]] = []
    y_indices, x_indices = np.where(mask)
    for start_y, start_x in zip(y_indices, x_indices, strict=False):
        if visited[start_y, start_x]:
            continue

        stack = [(int(start_y), int(start_x))]
        visited[start_y, start_x] = True
        area = 0
        x_min = x_max = int(start_x)
        y_min = y_max = int(start_y)
        while stack:
            y, x = stack.pop()
            area += 1
            x_min = min(x_min, x)
            x_max = max(x_max, x)
            y_min = min(y_min, y)
            y_max = max(y_max, y)
            for neighbor_y, neighbor_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if neighbor_y < 0 or neighbor_y >= height or neighbor_x < 0 or neighbor_x >= width:
                    continue
                if visited[neighbor_y, neighbor_x] or not mask[neighbor_y, neighbor_x]:
                    continue
                visited[neighbor_y, neighbor_x] = True
                stack.append((neighbor_y, neighbor_x))

        if area >= min_area:
            boxes.append((area, x_min, y_min, x_max, y_max))

    return boxes


def _hex(color: tuple[int, int, int]) -> str:
    return f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"
