from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from string import Template
from typing import Any
from uuid import uuid4

from PIL import Image

from app.services.image_analyzer import CharacterProfile
from app.services.openai_sprite_generator import build_openai_sprite_prompt


class ComfyUISpriteGenerationError(RuntimeError):
    """Raised when ComfyUI sprite generation fails."""


@dataclass(frozen=True)
class ComfyUISpriteResult:
    image_bytes: bytes
    prompt: str
    model: str
    quality: str
    size: str
    debug: dict[str, str]


async def list_comfyui_model_options(
    base_url: str,
    timeout_seconds: int = 30,
) -> dict[str, list[str]]:
    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - dependency is declared for runtime installs.
        raise ComfyUISpriteGenerationError("httpx is not installed") from exc

    normalized_base_url = base_url.rstrip("/")
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        object_info = await _get_object_info(client, normalized_base_url)
    return {
        "checkpoints": _model_choices(object_info, "CheckpointLoaderSimple", "ckpt_name"),
        "controlnets": _model_choices(object_info, "ControlNetLoader", "control_net_name"),
        "loras": _model_choices(object_info, "LoraLoader", "lora_name"),
    }


async def generate_comfyui_sprite_sheet(
    input_image_bytes: bytes,
    input_content_type: str,
    reference_image_path: Path,
    character_profile: CharacterProfile,
    base_url: str,
    workflow_path: Path,
    frame_size: int,
    columns: int,
    rows: int,
    style_reference_path: Path | None = None,
    extra_prompt: str | None = None,
    negative_prompt: str | None = None,
    checkpoint: str | None = None,
    controlnet: str | None = None,
    pixel_art_lora: str | None = None,
    seed: int | None = None,
    timeout_seconds: int = 300,
    poll_interval_seconds: float = 1.0,
) -> ComfyUISpriteResult:
    if not workflow_path.exists():
        raise ComfyUISpriteGenerationError(f"ComfyUI workflow file not found: {workflow_path}")

    prompt = _build_comfyui_prompt(
        character_profile=character_profile,
        frame_size=frame_size,
        columns=columns,
        rows=rows,
        has_style_reference=style_reference_path is not None,
        extra_prompt=extra_prompt,
    )
    negative = _build_negative_prompt(negative_prompt)
    workflow_template = _load_workflow_template(workflow_path)

    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - dependency is declared for runtime installs.
        raise ComfyUISpriteGenerationError("httpx is not installed") from exc

    normalized_base_url = base_url.rstrip("/")
    client_id = uuid4().hex
    resolved_seed = seed if seed is not None else int(uuid4().int % (2**31))
    logical_width = frame_size * columns
    logical_height = frame_size * rows

    try:
        async with httpx.AsyncClient(timeout=timeout_seconds) as client:
            checkpoint, controlnet, pixel_art_lora = await _resolve_workflow_model_values(
                client,
                normalized_base_url,
                workflow_template,
                checkpoint=checkpoint,
                controlnet=controlnet,
                pixel_art_lora=pixel_art_lora,
                style_reference_path=style_reference_path,
            )
            source_image = await _upload_image(
                client,
                normalized_base_url,
                filename="source-character.png",
                image_bytes=input_image_bytes,
                content_type=input_content_type or "image/png",
            )
            reference_image = await _upload_image(
                client,
                normalized_base_url,
                filename=reference_image_path.name,
                image_bytes=reference_image_path.read_bytes(),
                content_type="image/png",
            )
            style_reference_image = ""
            if style_reference_path is not None:
                style_reference_image = await _upload_image(
                    client,
                    normalized_base_url,
                    filename=style_reference_path.name,
                    image_bytes=style_reference_path.read_bytes(),
                    content_type=_content_type_for_path(style_reference_path),
                )

            workflow = _fill_workflow_template(
                workflow_template,
                {
                    "PROMPT": prompt,
                    "POSITIVE_PROMPT": prompt,
                    "NEGATIVE_PROMPT": negative,
                    "SOURCE_IMAGE": source_image,
                    "REFERENCE_IMAGE": reference_image,
                    "CONTROL_IMAGE": reference_image,
                    "STYLE_REFERENCE_IMAGE": style_reference_image,
                    "CHECKPOINT": checkpoint or "",
                    "CONTROLNET": controlnet or "",
                    "PIXEL_ART_LORA": pixel_art_lora or "",
                    "SEED": str(resolved_seed),
                    "WIDTH": str(logical_width),
                    "HEIGHT": str(logical_height),
                    "LOGICAL_WIDTH": str(logical_width),
                    "LOGICAL_HEIGHT": str(logical_height),
                    "FRAME_SIZE": str(frame_size),
                    "COLUMNS": str(columns),
                    "ROWS": str(rows),
                },
                {
                    "${SEED}": resolved_seed,
                    "${WIDTH}": logical_width,
                    "${HEIGHT}": logical_height,
                    "${LOGICAL_WIDTH}": logical_width,
                    "${LOGICAL_HEIGHT}": logical_height,
                    "${FRAME_SIZE}": frame_size,
                    "${COLUMNS}": columns,
                    "${ROWS}": rows,
                },
            )
            prompt_id = await _queue_prompt(client, normalized_base_url, workflow, client_id)
            history_item = await _wait_for_history(
                client,
                normalized_base_url,
                prompt_id,
                timeout_seconds=timeout_seconds,
                poll_interval_seconds=poll_interval_seconds,
            )
            output_image = _first_output_image(history_item)
            image_bytes = await _download_output_image(client, normalized_base_url, output_image)
    except OSError as exc:
        raise ComfyUISpriteGenerationError("ComfyUI input image could not be read") from exc

    _assert_openable_image(image_bytes)
    return ComfyUISpriteResult(
        image_bytes=image_bytes,
        prompt=prompt,
        model=f"comfyui:{workflow_path.stem}",
        quality="workflow",
        size=f"{logical_width}x{logical_height}",
        debug={
            "generation_mode": "comfyui_controlnet_ipadapter_lora",
            "ai_backend": "comfyui",
            "comfyui_base_url": normalized_base_url,
            "comfyui_workflow": str(workflow_path),
            "comfyui_prompt_id": prompt_id,
            "comfyui_client_id": client_id,
            "seed": str(resolved_seed),
            "source_image": source_image,
            "reference_image": reference_image,
            "control_image": reference_image,
            "style_reference_image": style_reference_image,
            "checkpoint": checkpoint or "",
            "controlnet": controlnet or "",
            "pixel_art_lora": pixel_art_lora or "",
        },
    )


def _build_comfyui_prompt(
    character_profile: CharacterProfile,
    frame_size: int,
    columns: int,
    rows: int,
    has_style_reference: bool,
    extra_prompt: str | None,
) -> str:
    control_guidance = (
        "Use the uploaded reference-character sheet as ControlNet pose/layout control. "
        "Use the uploaded source person image through IP-Adapter or equivalent image-reference conditioning. "
        "Use the uploaded detailed style example as style-reference conditioning when available. "
        "If the workflow has a pixel-art LoRA, apply it lightly so layout stays readable. "
        "The final result must remain one strict 3x3 sprite sheet."
    )
    combined_extra = f"{control_guidance}\n{extra_prompt.strip()}" if extra_prompt else control_guidance
    return build_openai_sprite_prompt(
        character_profile=character_profile,
        frame_size=frame_size,
        columns=columns,
        rows=rows,
        has_style_reference=has_style_reference,
        extra_prompt=combined_extra,
    )


def _build_negative_prompt(extra_negative_prompt: str | None) -> str:
    base = (
        "blurry, painterly, realistic render, photo, 3d render, gradients, anti-aliased edges, "
        "extra limbs, extra frames, missing frames, empty cells, wrong grid, text, labels, border, "
        "background scene, floor shadow, duplicated character, cropped body, inconsistent outfit"
    )
    if not extra_negative_prompt:
        return base
    return f"{base}, {extra_negative_prompt.strip()}"


def _load_workflow_template(workflow_path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(workflow_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ComfyUISpriteGenerationError("ComfyUI workflow file is not valid JSON") from exc
    except OSError as exc:
        raise ComfyUISpriteGenerationError("ComfyUI workflow file could not be read") from exc
    if not isinstance(payload, dict):
        raise ComfyUISpriteGenerationError("ComfyUI workflow JSON must be an object")
    return payload


def _validate_required_workflow_values(
    workflow_template: dict[str, Any],
    checkpoint: str | None,
    controlnet: str | None,
    pixel_art_lora: str | None,
    style_reference_path: Path | None,
) -> None:
    requirements = (
        ("${CHECKPOINT}", checkpoint, "COMFYUI_CHECKPOINT or request checkpoint"),
        ("${CONTROLNET}", controlnet, "COMFYUI_CONTROLNET or request controlnet"),
        ("${PIXEL_ART_LORA}", pixel_art_lora, "COMFYUI_PIXEL_ART_LORA or request pixel_art_lora"),
    )
    for placeholder, value, name in requirements:
        if _template_contains(workflow_template, placeholder) and not value:
            raise ComfyUISpriteGenerationError(f"{name} is required by the ComfyUI workflow")
    if _template_contains(workflow_template, "${STYLE_REFERENCE_IMAGE}") and style_reference_path is None:
        raise ComfyUISpriteGenerationError("style_reference_image is required by the ComfyUI workflow")


async def _resolve_workflow_model_values(
    client: Any,
    base_url: str,
    workflow_template: dict[str, Any],
    checkpoint: str | None,
    controlnet: str | None,
    pixel_art_lora: str | None,
    style_reference_path: Path | None,
) -> tuple[str | None, str | None, str | None]:
    needs_checkpoint = _template_contains(workflow_template, "${CHECKPOINT}") and not checkpoint
    needs_controlnet = _template_contains(workflow_template, "${CONTROLNET}") and not controlnet
    needs_lora = _template_contains(workflow_template, "${PIXEL_ART_LORA}") and not pixel_art_lora
    if _template_contains(workflow_template, "${STYLE_REFERENCE_IMAGE}") and style_reference_path is None:
        raise ComfyUISpriteGenerationError("style_reference_image is required by the ComfyUI workflow")

    object_info = None
    if needs_checkpoint or needs_controlnet or needs_lora:
        object_info = await _get_object_info(client, base_url)

    if needs_checkpoint and object_info is not None:
        checkpoint_choices = _model_choices(object_info, "CheckpointLoaderSimple", "ckpt_name")
        if not checkpoint_choices:
            raise ComfyUISpriteGenerationError(
                "ComfyUI did not report any installed checkpoints. "
                "Add a .safetensors or .ckpt model to ComfyUI/models/checkpoints, restart ComfyUI, "
                "then retry /api/comfyui-models."
            )
        checkpoint = checkpoint_choices[0]
    if needs_controlnet and object_info is not None:
        controlnet_choices = _model_choices(object_info, "ControlNetLoader", "control_net_name")
        if not controlnet_choices:
            raise ComfyUISpriteGenerationError(
                "ComfyUI did not report any installed ControlNet models. "
                "Add a ControlNet .safetensors model to ComfyUI/models/controlnet, restart ComfyUI, "
                "then retry /api/comfyui-models."
            )
        controlnet = controlnet_choices[0]
    if needs_lora and object_info is not None:
        lora_choices = _model_choices(object_info, "LoraLoader", "lora_name")
        if not lora_choices:
            raise ComfyUISpriteGenerationError(
                "ComfyUI did not report any installed LoRA models. "
                "Add a pixel-art LoRA .safetensors model to ComfyUI/models/loras, restart ComfyUI, "
                "then retry /api/comfyui-models."
            )
        pixel_art_lora = lora_choices[0]

    _validate_required_workflow_values(
        workflow_template,
        checkpoint=checkpoint,
        controlnet=controlnet,
        pixel_art_lora=pixel_art_lora,
        style_reference_path=style_reference_path,
    )
    return checkpoint, controlnet, pixel_art_lora


async def _get_object_info(client: Any, base_url: str) -> dict[str, Any]:
    try:
        response = await client.get(f"{base_url}/object_info")
    except Exception as exc:
        raise ComfyUISpriteGenerationError(
            f"ComfyUI is not reachable at {base_url}. Start ComfyUI, then retry."
        ) from exc
    if response.status_code >= 400:
        raise ComfyUISpriteGenerationError(_http_error_message(response, "ComfyUI object_info request failed"))
    try:
        payload = response.json()
    except json.JSONDecodeError as exc:
        raise ComfyUISpriteGenerationError("ComfyUI object_info response was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ComfyUISpriteGenerationError("ComfyUI object_info response had an unexpected shape")
    return payload


def _first_model_choice(object_info: dict[str, Any], class_type: str, input_name: str) -> str | None:
    node = object_info.get(class_type)
    if not isinstance(node, dict):
        return None
    inputs = node.get("input")
    if not isinstance(inputs, dict):
        return None
    required = inputs.get("required")
    if not isinstance(required, dict):
        return None
    return _first_choice_from_spec(required.get(input_name))


def _first_choice_from_spec(spec: Any) -> str | None:
    choices = _choices_from_spec(spec)
    return choices[0] if choices else None


def _model_choices(object_info: dict[str, Any], class_type: str, input_name: str) -> list[str]:
    node = object_info.get(class_type)
    if not isinstance(node, dict):
        return []
    inputs = node.get("input")
    if not isinstance(inputs, dict):
        return []
    required = inputs.get("required")
    if not isinstance(required, dict):
        return []
    return _choices_from_spec(required.get(input_name))


def _choices_from_spec(spec: Any) -> list[str]:
    if isinstance(spec, str):
        return [spec] if spec else []
    if not isinstance(spec, list):
        return []
    choices: list[str] = []
    for item in spec:
        if isinstance(item, str) and item:
            choices.append(item)
        elif isinstance(item, list):
            choices.extend(choice for choice in item if isinstance(choice, str) and choice)
    if not choices:
        return []
    seen: set[str] = set()
    unique_choices: list[str] = []
    for choice in choices:
        if choice in seen:
            continue
        seen.add(choice)
        unique_choices.append(choice)
    return unique_choices


def _template_contains(value: Any, placeholder: str) -> bool:
    if isinstance(value, dict):
        return any(_template_contains(item, placeholder) for item in value.values())
    if isinstance(value, list):
        return any(_template_contains(item, placeholder) for item in value)
    return isinstance(value, str) and placeholder in value


async def _upload_image(
    client: Any,
    base_url: str,
    filename: str,
    image_bytes: bytes,
    content_type: str,
) -> str:
    safe_name = _safe_upload_filename(filename)
    files = {"image": (safe_name, image_bytes, content_type)}
    data = {"type": "input", "overwrite": "true"}
    try:
        response = await client.post(f"{base_url}/upload/image", data=data, files=files)
    except Exception as exc:
        raise ComfyUISpriteGenerationError("ComfyUI image upload failed") from exc
    if response.status_code >= 400:
        raise ComfyUISpriteGenerationError(_http_error_message(response, "ComfyUI image upload failed"))

    try:
        payload = response.json()
    except json.JSONDecodeError as exc:
        raise ComfyUISpriteGenerationError("ComfyUI image upload response was not valid JSON") from exc
    if not isinstance(payload, dict):
        raise ComfyUISpriteGenerationError("ComfyUI image upload response had an unexpected shape")

    uploaded_filename = payload.get("name") or payload.get("filename") or safe_name
    if not isinstance(uploaded_filename, str) or not uploaded_filename:
        raise ComfyUISpriteGenerationError("ComfyUI image upload did not return a filename")
    subfolder = payload.get("subfolder")
    if isinstance(subfolder, str) and subfolder:
        return f"{subfolder}/{uploaded_filename}"
    return uploaded_filename


async def _queue_prompt(client: Any, base_url: str, workflow: dict[str, Any], client_id: str) -> str:
    try:
        response = await client.post(f"{base_url}/prompt", json={"prompt": workflow, "client_id": client_id})
    except Exception as exc:
        raise ComfyUISpriteGenerationError("ComfyUI prompt queue request failed") from exc
    if response.status_code >= 400:
        raise ComfyUISpriteGenerationError(_http_error_message(response, "ComfyUI prompt queue request failed"))

    try:
        payload = response.json()
    except json.JSONDecodeError as exc:
        raise ComfyUISpriteGenerationError("ComfyUI prompt queue response was not valid JSON") from exc
    prompt_id = payload.get("prompt_id") if isinstance(payload, dict) else None
    if not isinstance(prompt_id, str) or not prompt_id:
        raise ComfyUISpriteGenerationError("ComfyUI prompt queue response did not include prompt_id")
    return prompt_id


async def _wait_for_history(
    client: Any,
    base_url: str,
    prompt_id: str,
    timeout_seconds: int,
    poll_interval_seconds: float,
) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    interval = max(0.2, poll_interval_seconds)
    while loop.time() < deadline:
        try:
            response = await client.get(f"{base_url}/history/{prompt_id}")
        except Exception as exc:
            raise ComfyUISpriteGenerationError("ComfyUI history request failed") from exc
        if response.status_code >= 400:
            raise ComfyUISpriteGenerationError(_http_error_message(response, "ComfyUI history request failed"))

        try:
            payload = response.json()
        except json.JSONDecodeError as exc:
            raise ComfyUISpriteGenerationError("ComfyUI history response was not valid JSON") from exc
        if isinstance(payload, dict):
            item = payload.get(prompt_id)
            if isinstance(item, dict):
                status = item.get("status")
                if isinstance(status, dict) and status.get("status_str") == "error":
                    raise ComfyUISpriteGenerationError("ComfyUI workflow failed")
                outputs = item.get("outputs")
                if isinstance(outputs, dict) and outputs:
                    return item
        await asyncio.sleep(interval)
    raise ComfyUISpriteGenerationError("ComfyUI workflow timed out")


def _first_output_image(history_item: dict[str, Any]) -> dict[str, str]:
    outputs = history_item.get("outputs")
    if not isinstance(outputs, dict):
        raise ComfyUISpriteGenerationError("ComfyUI history did not include outputs")

    for node_output in outputs.values():
        if not isinstance(node_output, dict):
            continue
        images = node_output.get("images")
        if not isinstance(images, list):
            continue
        for image in images:
            if not isinstance(image, dict):
                continue
            filename = image.get("filename")
            if isinstance(filename, str) and filename:
                return {
                    "filename": filename,
                    "subfolder": image.get("subfolder") if isinstance(image.get("subfolder"), str) else "",
                    "type": image.get("type") if isinstance(image.get("type"), str) else "output",
                }
    raise ComfyUISpriteGenerationError("ComfyUI workflow did not return an output image")


async def _download_output_image(client: Any, base_url: str, image: dict[str, str]) -> bytes:
    try:
        response = await client.get(f"{base_url}/view", params=image)
    except Exception as exc:
        raise ComfyUISpriteGenerationError("ComfyUI output image download failed") from exc
    if response.status_code >= 400:
        raise ComfyUISpriteGenerationError(_http_error_message(response, "ComfyUI output image download failed"))
    return response.content


def _fill_workflow_template(
    value: Any,
    replacements: dict[str, str],
    typed_replacements: dict[str, int | float],
) -> Any:
    if isinstance(value, dict):
        return {key: _fill_workflow_template(item, replacements, typed_replacements) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill_workflow_template(item, replacements, typed_replacements) for item in value]
    if not isinstance(value, str):
        return value
    if value in typed_replacements:
        return typed_replacements[value]
    return Template(value).safe_substitute(replacements)


def _assert_openable_image(image_bytes: bytes) -> None:
    try:
        with Image.open(BytesIO(image_bytes)) as image:
            image.verify()
    except OSError as exc:
        raise ComfyUISpriteGenerationError("ComfyUI returned data that was not a valid image") from exc


def _content_type_for_path(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in {".jpg", ".jpeg"}:
        return "image/jpeg"
    if suffix == ".webp":
        return "image/webp"
    return "image/png"


def _safe_upload_filename(filename: str) -> str:
    stem = Path(filename).stem or "image"
    suffix = Path(filename).suffix.lower() or ".png"
    safe_stem = "".join(character if character.isalnum() or character in {"-", "_"} else "-" for character in stem)
    return f"{safe_stem[:64] or 'image'}{suffix}"


def _http_error_message(response: Any, fallback: str) -> str:
    try:
        payload = response.json()
    except json.JSONDecodeError:
        return f"{fallback} with HTTP {response.status_code}"
    if isinstance(payload, dict):
        error = payload.get("error")
        if isinstance(error, str) and error:
            return f"{fallback}: {error}"
        if isinstance(error, dict):
            message = error.get("message")
            if isinstance(message, str) and message:
                return f"{fallback}: {message}"
        details = payload.get("details")
        if isinstance(details, str) and details:
            return f"{fallback}: {details}"
    return f"{fallback} with HTTP {response.status_code}"
