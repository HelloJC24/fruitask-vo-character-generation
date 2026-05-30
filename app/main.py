from __future__ import annotations

import hashlib
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageFilter

from app.config import get_settings
from app.models.requests import (
    GenerateHairstyleRequest,
    GenerateProfileRequest,
    GenerateSpriteRequest,
    GenerateSpriteWithAIRequest,
    GenerateSpriteWithCustomRequest,
)
from app.models.responses import (
    DetectedColors,
    GenerateHairstyleResponse,
    GenerateProfileResponse,
    GenerateSpriteResponse,
    PhaserConfig,
    build_frame_metadata,
)
from app.services.hairstyle_generator import (
    HairstyleGenerationError,
    generate_hairstyle_layer,
    generate_traced_hairstyle_layer,
    parse_hex_color,
)
from app.services.custom_layer_sprite_generator import (
    CustomLayerGenerationError,
    CustomLayerPaths,
    generate_custom_layer_sprite_sheet,
)
from app.services.hairstyle_detector import HairstyleDetectionError, detect_hairstyle
from app.services.image_analyzer import ImageAnalysisError, analyze_character_image
from app.services.image_downloader import (
    ImageDownloadError,
    ImageTooLargeError,
    UnsupportedImageFormatError,
    download_image,
)
from app.services.openai_sprite_generator import (
    OpenAISpriteGenerationError,
    generate_openai_sprite_sheet,
)
from app.services.comfyui_sprite_generator import (
    ComfyUISpriteGenerationError,
    generate_comfyui_sprite_sheet,
    list_comfyui_model_options,
)
from app.services.profile_generator import (
    ProfileGenerationError,
    generate_profile_image,
)
from app.services.sprite_generator import SpriteGenerationError, SpriteGenerator
from app.services.sprite_postprocessor import SpritePostProcessingError, postprocess_sprite_sheet
from app.services.storage import SpriteStorage, StorageError


settings = get_settings()
settings.output_dir.mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="2D Character Sprite Generator",
    version="1.0.0",
    description="Generate Phaser-ready 3x3 pixel-art character sprite sheets.",
)
app.mount("/outputs", StaticFiles(directory=settings.output_dir), name="outputs")
app.mount("/static", StaticFiles(directory=settings.static_dir), name="static")

sprite_generator = SpriteGenerator(settings)
sprite_storage = SpriteStorage(settings)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/comfyui-models")
async def comfyui_models() -> dict[str, list[str]]:
    try:
        return await list_comfyui_model_options(
            base_url=settings.comfyui_base_url,
            timeout_seconds=min(settings.comfyui_timeout_seconds, 30),
        )
    except ComfyUISpriteGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/generate-sprite", response_model=GenerateSpriteResponse)
async def generate_sprite(payload: GenerateSpriteRequest) -> GenerateSpriteResponse:
    reference_path = _resolve_reference_image(payload.reference_image)
    if not reference_path.exists():
        raise HTTPException(status_code=400, detail="Missing reference-character.png")
    profile_path = _resolve_profile_image(payload.profile_image)
    if payload.generate_profile and not profile_path.exists():
        raise HTTPException(status_code=400, detail="Missing profile.png")
    hair_layer_path = _resolve_optional_output_png(payload.hair_layer, "hair_layer")
    head_overlay_path = _resolve_optional_output_png(payload.head_overlay, "head_overlay")

    width = payload.frame_size * payload.columns
    height = payload.frame_size * payload.rows

    try:
        downloaded = await download_image(payload.image_url, settings.max_image_size_bytes)
        character_profile = analyze_character_image(
            downloaded.content,
            allow_missing_hair=payload.hairstyle_detect,
        )
        character_profile = _profile_with_shirt_detection(character_profile, payload.auto_detect_shirts)
        auto_hairstyle = None
        if payload.hairstyle_detect and hair_layer_path is None:
            auto_hairstyle = _generate_detected_hairstyle(
                image_bytes=downloaded.content,
                reference_path=reference_path,
                character_profile=character_profile,
                gender="male",
            )
            hair_layer_path = auto_hairstyle["hair_layer_path"]
            head_overlay_path = auto_hairstyle["head_overlay_path"] or head_overlay_path

        generated_png = await sprite_generator.generate_sprite_sheet(
            input_image_bytes=downloaded.content,
            reference_image_path=reference_path,
            character_profile=character_profile,
            output_width=width,
            output_height=height,
            hair_layer_path=hair_layer_path,
            head_overlay_path=head_overlay_path,
        )
        processed_png = postprocess_sprite_sheet(
            generated_png,
            frame_size=payload.frame_size,
            columns=payload.columns,
            rows=payload.rows,
        )
        detected_colors = _detected_colors(character_profile)
        stored_profile = None
        profile_size = None
        if payload.generate_profile:
            stored_profile, profile_size = _generate_profile_output(
                profile_path=profile_path,
                character_profile=character_profile,
                hairstyle_style=auto_hairstyle["style"] if auto_hairstyle else None,
                detected_colors=detected_colors,
                hair_layer_url=auto_hairstyle["hair_layer_url"] if auto_hairstyle else payload.hair_layer,
                head_overlay_url=auto_hairstyle["head_overlay_url"] if auto_hairstyle else payload.head_overlay,
                hairstyle_preview_url=auto_hairstyle["preview_url"] if auto_hairstyle else None,
                auto_detect_shirts=payload.auto_detect_shirts,
            )
        metadata = {
            "success": True,
            "width": width,
            "height": height,
            "frame_width": payload.frame_size,
            "frame_height": payload.frame_size,
            "character_description": character_profile.description,
            "detected_colors": detected_colors.model_dump(),
            "hairstyle_detect": payload.hairstyle_detect,
            "auto_detect_shirts": payload.auto_detect_shirts,
            "hairstyle_detected": auto_hairstyle["style"] if auto_hairstyle else None,
            "hairstyle_detection_debug": auto_hairstyle["debug"] if auto_hairstyle else None,
            "hair_layer": auto_hairstyle["hair_layer_url"] if auto_hairstyle else payload.hair_layer,
            "head_overlay": auto_hairstyle["head_overlay_url"] if auto_hairstyle else payload.head_overlay,
            "hairstyle_preview": auto_hairstyle["preview_url"] if auto_hairstyle else None,
            "generate_profile": payload.generate_profile,
            "profile": stored_profile.url if stored_profile else None,
            "frames": [frame.model_dump() for frame in build_frame_metadata(payload.frame_size, payload.columns)],
        }
        stored = sprite_storage.save_png(processed_png, metadata=metadata)
    except ImageTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except UnsupportedImageFormatError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except ImageDownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImageAnalysisError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HairstyleDetectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HairstyleGenerationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SpriteGenerationError as exc:
        raise HTTPException(status_code=502, detail=f"AI provider failure: {exc}") from exc
    except SpritePostProcessingError as exc:
        raise HTTPException(status_code=500, detail=f"Post-processing failure: {exc}") from exc
    except ProfileGenerationError as exc:
        raise HTTPException(status_code=500, detail=f"Profile generation failure: {exc}") from exc
    except StorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return GenerateSpriteResponse(
        success=True,
        sprite_sheet_url=stored.url,
        width=width,
        height=height,
        frame_width=payload.frame_size,
        frame_height=payload.frame_size,
        frames=build_frame_metadata(payload.frame_size, payload.columns),
        phaser_config=PhaserConfig(frameWidth=payload.frame_size, frameHeight=payload.frame_size),
        character_description=character_profile.description,
        detected_colors=detected_colors,
        hairstyle_detected=auto_hairstyle["style"] if auto_hairstyle else None,
        hairstyle_detection_confidence=auto_hairstyle["confidence"] if auto_hairstyle else None,
        hairstyle_detection_debug=auto_hairstyle["debug"] if auto_hairstyle else None,
        hair_layer_url=auto_hairstyle["hair_layer_url"] if auto_hairstyle else payload.hair_layer,
        hairstyle_preview_url=auto_hairstyle["preview_url"] if auto_hairstyle else None,
        head_overlay_url=auto_hairstyle["head_overlay_url"] if auto_hairstyle else payload.head_overlay,
        profile_url=stored_profile.url if stored_profile else None,
        profile_width=profile_size[0] if profile_size else None,
        profile_height=profile_size[1] if profile_size else None,
    )


@app.post("/api/generate-sprite-with-ai", response_model=GenerateSpriteResponse)
async def generate_sprite_with_ai(payload: GenerateSpriteWithAIRequest) -> GenerateSpriteResponse:
    backend = (payload.backend or settings.ai_sprite_backend).strip().lower()
    if backend not in {"openai", "comfyui"}:
        raise HTTPException(status_code=400, detail="backend must be openai or comfyui")
    if backend == "openai" and not settings.openai_api_key:
        raise HTTPException(status_code=400, detail="OPENAI_API_KEY or AI_IMAGE_API_KEY is required")
    if backend == "comfyui" and settings.comfyui_workflow_path is None:
        raise HTTPException(status_code=400, detail="COMFYUI_WORKFLOW_PATH is required when backend is comfyui")

    reference_path = _resolve_reference_image(payload.reference_image)
    if not reference_path.exists():
        raise HTTPException(status_code=400, detail="Missing reference-character.png")
    style_reference_path = _resolve_style_reference_image(payload.style_reference_image)

    width = payload.frame_size * payload.columns
    height = payload.frame_size * payload.rows
    model = payload.model or settings.openai_image_model
    quality = payload.quality or settings.openai_image_quality
    effective_style_reference_path = style_reference_path
    layout_retry_debug: dict[str, str] | None = None

    try:
        downloaded = await download_image(payload.image_url, settings.max_image_size_bytes)
        character_profile = analyze_character_image(
            downloaded.content,
            allow_missing_hair=True,
        )
        character_profile = _profile_with_shirt_detection(character_profile, payload.auto_detect_shirts)
        detected_colors = _detected_colors(character_profile)

        if backend == "openai":
            ai_result = await generate_openai_sprite_sheet(
                input_image_bytes=downloaded.content,
                input_content_type=downloaded.content_type,
                reference_image_path=reference_path,
                style_reference_path=style_reference_path,
                character_profile=character_profile,
                api_key=settings.openai_api_key or "",
                model=model,
                size=settings.openai_image_size,
                quality=quality,
                frame_size=payload.frame_size,
                columns=payload.columns,
                rows=payload.rows,
                extra_prompt=payload.extra_prompt,
                timeout_seconds=settings.openai_request_timeout_seconds,
            )
        else:
            ai_result = await generate_comfyui_sprite_sheet(
                input_image_bytes=downloaded.content,
                input_content_type=downloaded.content_type,
                reference_image_path=reference_path,
                style_reference_path=style_reference_path,
                character_profile=character_profile,
                base_url=settings.comfyui_base_url,
                workflow_path=settings.comfyui_workflow_path,
                frame_size=payload.frame_size,
                columns=payload.columns,
                rows=payload.rows,
                extra_prompt=payload.extra_prompt,
                negative_prompt=payload.negative_prompt,
                checkpoint=payload.checkpoint or settings.comfyui_checkpoint,
                controlnet=payload.controlnet or settings.comfyui_controlnet,
                pixel_art_lora=payload.pixel_art_lora or settings.comfyui_pixel_art_lora,
                seed=payload.seed,
                timeout_seconds=settings.comfyui_timeout_seconds,
                poll_interval_seconds=settings.comfyui_poll_interval_seconds,
            )

        generation_mode = ai_result.debug.get(
            "generation_mode",
            "openai_detailed" if backend == "openai" else "comfyui_controlnet_ipadapter_lora",
        )

        raw_stored = None
        if payload.keep_raw_output:
            raw_stored = sprite_storage.save_png(
                ai_result.image_bytes,
                metadata={
                    "success": True,
                    "generation_mode": f"{backend}_raw",
                    "ai_backend": backend,
                    "model": ai_result.model,
                    "quality": ai_result.quality,
                    "size": ai_result.size,
                    "reference_image": payload.reference_image,
                    "style_reference_image": effective_style_reference_path.name if effective_style_reference_path else None,
                    "character_description": character_profile.description,
                    "detected_colors": detected_colors.model_dump(),
                    "ai_debug": ai_result.debug,
                },
                filename_prefix=f"{backend}-raw-sprite",
            )

        try:
            raw_validation_debug = _validate_openai_raw_layout(
                ai_result.image_bytes,
                columns=payload.columns,
                rows=payload.rows,
            )
        except SpritePostProcessingError as exc:
            if backend != "openai" or not payload.retry_on_layout_failure:
                raise

            first_raw_url = raw_stored.url if raw_stored else ""
            retry_reason = str(exc)
            ai_result = await generate_openai_sprite_sheet(
                input_image_bytes=downloaded.content,
                input_content_type=downloaded.content_type,
                reference_image_path=reference_path,
                style_reference_path=None,
                character_profile=character_profile,
                api_key=settings.openai_api_key or "",
                model=model,
                size=settings.openai_image_size,
                quality=quality,
                frame_size=payload.frame_size,
                columns=payload.columns,
                rows=payload.rows,
                extra_prompt=_openai_layout_retry_prompt(payload.extra_prompt, retry_reason),
                timeout_seconds=settings.openai_request_timeout_seconds,
            )
            effective_style_reference_path = None
            generation_mode = "openai_detailed_layout_retry"
            layout_retry_debug = {
                "layout_retry": "true",
                "layout_retry_reason": retry_reason,
                "first_raw_sprite_sheet": first_raw_url,
                "style_reference_disabled_on_retry": "true",
            }
            if payload.keep_raw_output:
                raw_stored = sprite_storage.save_png(
                    ai_result.image_bytes,
                    metadata={
                        "success": True,
                        "generation_mode": "openai_raw_layout_retry",
                        "ai_backend": backend,
                        "model": ai_result.model,
                        "quality": ai_result.quality,
                        "size": ai_result.size,
                        "reference_image": payload.reference_image,
                        "style_reference_image": None,
                        "character_description": character_profile.description,
                        "detected_colors": detected_colors.model_dump(),
                        "ai_debug": ai_result.debug,
                        "layout_retry": layout_retry_debug,
                    },
                    filename_prefix=f"{backend}-raw-sprite",
                )
            try:
                raw_validation_debug = _validate_openai_raw_layout(
                    ai_result.image_bytes,
                    columns=payload.columns,
                    rows=payload.rows,
                )
            except SpritePostProcessingError as retry_exc:
                raise SpritePostProcessingError(
                    f"{retry_exc} Automatic OpenAI layout retry also failed."
                    + (f" First raw output: {first_raw_url}." if first_raw_url else "")
                ) from retry_exc
            raw_validation_debug.update(layout_retry_debug)

        processed_png = postprocess_sprite_sheet(
            ai_result.image_bytes,
            frame_size=payload.frame_size,
            columns=payload.columns,
            rows=payload.rows,
        )
        validation_debug = _validate_processed_sprite_sheet(
            processed_png,
            frame_size=payload.frame_size,
            columns=payload.columns,
            rows=payload.rows,
        )
        metadata = {
            "success": True,
            "generation_mode": generation_mode,
            "ai_backend": backend,
            "width": width,
            "height": height,
            "frame_width": payload.frame_size,
            "frame_height": payload.frame_size,
            "character_description": character_profile.description,
            "detected_colors": detected_colors.model_dump(),
            "auto_detect_shirts": payload.auto_detect_shirts,
            "ai_model": ai_result.model,
            "ai_quality": ai_result.quality,
            "ai_size": ai_result.size,
            "raw_sprite_sheet": raw_stored.url if raw_stored else None,
            "reference_image": payload.reference_image,
            "style_reference_image": effective_style_reference_path.name if effective_style_reference_path else None,
            "ai_debug": ai_result.debug,
            "layout_retry": layout_retry_debug,
            "raw_validation_debug": raw_validation_debug,
            "validation_debug": validation_debug,
            "frames": [frame.model_dump() for frame in build_frame_metadata(payload.frame_size, payload.columns)],
        }
        stored = sprite_storage.save_png(processed_png, metadata=metadata)
    except ImageTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except UnsupportedImageFormatError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except ImageDownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImageAnalysisError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OpenAISpriteGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except ComfyUISpriteGenerationError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    except SpritePostProcessingError as exc:
        raise HTTPException(status_code=500, detail=f"Post-processing failure: {exc}") from exc
    except StorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return GenerateSpriteResponse(
        success=True,
        sprite_sheet_url=stored.url,
        width=width,
        height=height,
        frame_width=payload.frame_size,
        frame_height=payload.frame_size,
        frames=build_frame_metadata(payload.frame_size, payload.columns),
        phaser_config=PhaserConfig(frameWidth=payload.frame_size, frameHeight=payload.frame_size),
        character_description=character_profile.description,
        detected_colors=detected_colors,
        generation_mode=generation_mode,
        ai_model=ai_result.model,
        ai_quality=ai_result.quality,
        raw_sprite_sheet_url=raw_stored.url if raw_stored else None,
        validation_debug=validation_debug,
    )


@app.post("/api/generate-sprite-with-custom", response_model=GenerateSpriteResponse)
async def generate_sprite_with_custom(payload: GenerateSpriteWithCustomRequest) -> GenerateSpriteResponse:
    layer_paths = CustomLayerPaths(
        skintone=_resolve_custom_reference_layer(payload.skintone_reference),
        tshirt=_resolve_custom_reference_layer(payload.tshirt_reference),
        pants=_resolve_custom_reference_layer(payload.pants_reference),
        shoes=_resolve_custom_reference_layer(payload.shoes_reference),
    )

    width = payload.frame_size * payload.columns
    height = payload.frame_size * payload.rows

    try:
        downloaded = await download_image(payload.image_url, settings.max_image_size_bytes)
        character_profile = analyze_character_image(
            downloaded.content,
            allow_missing_hair=True,
        )
        character_profile = _profile_with_shirt_detection(character_profile, payload.auto_detect_shirts)
        detected_colors = _detected_colors(character_profile)
        generated_png = generate_custom_layer_sprite_sheet(
            layer_paths=layer_paths,
            character_profile=character_profile,
            output_width=width,
            output_height=height,
        )
        processed_png = postprocess_sprite_sheet(
            generated_png,
            frame_size=payload.frame_size,
            columns=payload.columns,
            rows=payload.rows,
        )
        validation_debug = _validate_processed_sprite_sheet(
            processed_png,
            frame_size=payload.frame_size,
            columns=payload.columns,
            rows=payload.rows,
        )
        metadata = {
            "success": True,
            "generation_mode": "custom_layers",
            "width": width,
            "height": height,
            "frame_width": payload.frame_size,
            "frame_height": payload.frame_size,
            "character_description": character_profile.description,
            "detected_colors": detected_colors.model_dump(),
            "auto_detect_shirts": payload.auto_detect_shirts,
            "custom_layers": {
                "skintone": layer_paths.skintone.name,
                "tshirt": layer_paths.tshirt.name,
                "pants": layer_paths.pants.name,
                "shoes": layer_paths.shoes.name,
            },
            "validation_debug": validation_debug,
            "frames": [frame.model_dump() for frame in build_frame_metadata(payload.frame_size, payload.columns)],
        }
        stored = sprite_storage.save_png(
            processed_png,
            metadata=metadata,
            filename_prefix="generated-custom-sprite",
        )
    except ImageTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except UnsupportedImageFormatError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except ImageDownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImageAnalysisError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except CustomLayerGenerationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except SpritePostProcessingError as exc:
        raise HTTPException(status_code=500, detail=f"Post-processing failure: {exc}") from exc
    except StorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return GenerateSpriteResponse(
        success=True,
        sprite_sheet_url=stored.url,
        width=width,
        height=height,
        frame_width=payload.frame_size,
        frame_height=payload.frame_size,
        frames=build_frame_metadata(payload.frame_size, payload.columns),
        phaser_config=PhaserConfig(frameWidth=payload.frame_size, frameHeight=payload.frame_size),
        character_description=character_profile.description,
        detected_colors=detected_colors,
        generation_mode="custom_layers",
        validation_debug=validation_debug,
    )


@app.post("/api/generate-profile", response_model=GenerateProfileResponse)
async def generate_profile(payload: GenerateProfileRequest) -> GenerateProfileResponse:
    reference_path = _resolve_reference_image(payload.reference_image)
    if not reference_path.exists():
        raise HTTPException(status_code=400, detail="Missing reference-character.png")
    profile_path = _resolve_profile_image(payload.profile_image)
    if not profile_path.exists():
        raise HTTPException(status_code=400, detail="Missing profile.png")

    hair_layer_path = _resolve_optional_output_png(payload.hair_layer, "hair_layer")
    head_overlay_path = _resolve_optional_output_png(payload.head_overlay, "head_overlay")

    try:
        downloaded = await download_image(payload.image_url, settings.max_image_size_bytes)
        character_profile = analyze_character_image(
            downloaded.content,
            allow_missing_hair=payload.hairstyle_detect,
        )
        character_profile = _profile_with_shirt_detection(character_profile, payload.auto_detect_shirts)
        auto_hairstyle = None
        if payload.hairstyle_detect and hair_layer_path is None:
            auto_hairstyle = _generate_detected_hairstyle(
                image_bytes=downloaded.content,
                reference_path=reference_path,
                character_profile=character_profile,
                gender="male",
            )
            hair_layer_path = auto_hairstyle["hair_layer_path"]
            head_overlay_path = auto_hairstyle["head_overlay_path"] or head_overlay_path

        detected_colors = _detected_colors(character_profile)
        stored_profile, profile_size = _generate_profile_output(
            profile_path=profile_path,
            character_profile=character_profile,
            hairstyle_style=auto_hairstyle["style"] if auto_hairstyle else None,
            detected_colors=detected_colors,
            hair_layer_url=auto_hairstyle["hair_layer_url"] if auto_hairstyle else payload.hair_layer,
            head_overlay_url=auto_hairstyle["head_overlay_url"] if auto_hairstyle else payload.head_overlay,
            hairstyle_preview_url=auto_hairstyle["preview_url"] if auto_hairstyle else None,
            auto_detect_shirts=payload.auto_detect_shirts,
        )
    except ImageTooLargeError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except UnsupportedImageFormatError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc
    except ImageDownloadError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except ImageAnalysisError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HairstyleDetectionError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HairstyleGenerationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except ProfileGenerationError as exc:
        raise HTTPException(status_code=500, detail=f"Profile generation failure: {exc}") from exc
    except StorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return GenerateProfileResponse(
        success=True,
        profile_url=stored_profile.url,
        width=profile_size[0],
        height=profile_size[1],
        character_description=character_profile.description,
        detected_colors=detected_colors,
        hairstyle_detected=auto_hairstyle["style"] if auto_hairstyle else None,
        hairstyle_detection_confidence=auto_hairstyle["confidence"] if auto_hairstyle else None,
        hairstyle_detection_debug=auto_hairstyle["debug"] if auto_hairstyle else None,
        hair_layer_url=auto_hairstyle["hair_layer_url"] if auto_hairstyle else payload.hair_layer,
        hairstyle_preview_url=auto_hairstyle["preview_url"] if auto_hairstyle else None,
        head_overlay_url=auto_hairstyle["head_overlay_url"] if auto_hairstyle else payload.head_overlay,
    )


@app.post("/api/generate-hairstyle", response_model=GenerateHairstyleResponse)
async def generate_hairstyle(payload: GenerateHairstyleRequest) -> GenerateHairstyleResponse:
    reference_path = _resolve_reference_image(payload.reference_image)
    if not reference_path.exists():
        raise HTTPException(status_code=400, detail="Missing reference-character.png")

    try:
        generated = generate_hairstyle_layer(
            reference_image_path=reference_path,
            style=payload.style,
            gender=payload.gender,
            seed=payload.seed,
            hair_color=parse_hex_color(payload.hair_color),
            skin_tone=parse_hex_color(payload.skin_tone),
        )
        style_id = f"hair-{generated.seed:x}-{generated.style}"
        metadata = {
            "success": True,
            "hair_style_id": style_id,
            "style": generated.style,
            "gender": generated.gender,
            "seed": generated.seed,
            "width": 96,
            "height": 96,
            "frame_width": 32,
            "frame_height": 32,
            "reference_image": payload.reference_image,
            "frames": [frame.model_dump() for frame in build_frame_metadata()],
        }
        layer = sprite_storage.save_png(
            generated.hair_layer_png,
            metadata=metadata,
            filename_prefix="hair-style",
            file_id=style_id,
        )
        preview = sprite_storage.save_png(
            generated.preview_png,
            metadata=None,
            filename_prefix="hair-preview",
            file_id=style_id,
        )
        head_overlay_url = None
        if generated.head_overlay_png is not None:
            head_overlay = sprite_storage.save_png(
                generated.head_overlay_png,
                metadata=None,
                filename_prefix="head-overlay",
                file_id=style_id,
            )
            head_overlay_url = head_overlay.url
    except HairstyleGenerationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except StorageError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return GenerateHairstyleResponse(
        success=True,
        hair_style_id=style_id,
        style=generated.style,
        gender=generated.gender,
        seed=generated.seed,
        hair_layer_url=layer.url,
        preview_url=preview.url,
        head_overlay_url=head_overlay_url,
        width=96,
        height=96,
        frame_width=32,
        frame_height=32,
        frames=build_frame_metadata(),
        reference_image=payload.reference_image,
    )


def _resolve_reference_image(reference_image: str) -> Path:
    if reference_image == "reference-character.png":
        return settings.reference_image_path

    candidate = (settings.static_dir / Path(reference_image).name).resolve()
    static_root = settings.static_dir.resolve()
    if not candidate.is_relative_to(static_root):
        raise HTTPException(status_code=400, detail="reference_image must be in app/static")
    return candidate


def _resolve_profile_image(profile_image: str) -> Path:
    if profile_image == "profile.png":
        return settings.profile_image_path

    candidate = (settings.static_dir / Path(profile_image).name).resolve()
    static_root = settings.static_dir.resolve()
    if not candidate.is_relative_to(static_root):
        raise HTTPException(status_code=400, detail="profile_image must be in app/static")
    return candidate


def _resolve_style_reference_image(style_reference_image: str | None) -> Path | None:
    if style_reference_image is None:
        return None

    filename = Path(style_reference_image).name
    candidates = (
        settings.static_dir / filename,
        settings.profile_image_path.parent / filename,
    )
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved

    raise HTTPException(status_code=400, detail=f"style_reference_image file not found: {filename}")


def _resolve_custom_reference_layer(reference_layer: str) -> Path:
    filename = Path(reference_layer).name
    candidates = (
        settings.static_dir / filename,
        settings.profile_image_path.parent / filename,
    )
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved.exists():
            return resolved

    raise HTTPException(status_code=400, detail=f"custom reference layer file not found: {filename}")


def _resolve_optional_output_png(value: str | None, field_name: str) -> Path | None:
    if value is None:
        return None
    filename = value.removeprefix("/outputs/")
    candidate = (settings.output_dir / Path(filename).name).resolve()
    output_root = settings.output_dir.resolve()
    if not candidate.is_relative_to(output_root):
        raise HTTPException(status_code=400, detail=f"{field_name} must be in /outputs")
    if candidate.suffix.lower() != ".png":
        raise HTTPException(status_code=400, detail=f"{field_name} must be a PNG")
    if not candidate.exists():
        raise HTTPException(status_code=400, detail=f"{field_name} file not found")
    return candidate


def _profile_with_shirt_detection(character_profile, enabled: bool):
    if enabled:
        return character_profile
    return replace(character_profile, top_style="unknown")


def _generate_detected_hairstyle(
    image_bytes: bytes,
    reference_path: Path,
    character_profile,
    gender: str,
) -> dict[str, object]:
    detected = detect_hairstyle(image_bytes)
    seed = _stable_hairstyle_seed(
        image_bytes,
        detected.style,
        character_profile.hair_color,
        character_profile.skin_tone,
    )
    generated = generate_traced_hairstyle_layer(
        reference_image_path=reference_path,
        input_image_bytes=image_bytes,
        fallback_style=detected.style,
        gender=gender,
        seed=seed,
        hair_color=character_profile.hair_color,
        skin_tone=character_profile.skin_tone,
    )
    debug = {**detected.debug, **(generated.debug or {})}
    style_id = f"hair-auto-{seed:x}-{generated.style}"
    metadata = {
        "success": True,
        "hair_style_id": style_id,
        "style": generated.style,
        "gender": generated.gender,
        "seed": generated.seed,
        "detection_confidence": detected.confidence,
        "detection_debug": debug,
        "width": 96,
        "height": 96,
        "frame_width": 32,
        "frame_height": 32,
        "frames": [frame.model_dump() for frame in build_frame_metadata()],
    }
    layer = sprite_storage.save_png(
        generated.hair_layer_png,
        metadata=metadata,
        filename_prefix="hair-style",
        file_id=style_id,
    )
    preview = sprite_storage.save_png(
        generated.preview_png,
        metadata=None,
        filename_prefix="hair-preview",
        file_id=style_id,
    )
    head_overlay_path = None
    head_overlay_url = None
    if generated.head_overlay_png is not None:
        head_overlay = sprite_storage.save_png(
            generated.head_overlay_png,
            metadata=None,
            filename_prefix="head-overlay",
            file_id=style_id,
        )
        head_overlay_path = head_overlay.path
        head_overlay_url = head_overlay.url

    return {
        "style": generated.style,
        "confidence": detected.confidence,
        "debug": debug,
        "hair_layer_path": layer.path,
        "hair_layer_url": layer.url,
        "preview_url": preview.url,
        "head_overlay_path": head_overlay_path,
        "head_overlay_url": head_overlay_url,
    }


def _generate_profile_output(
    profile_path: Path,
    character_profile,
    hairstyle_style: str | None,
    detected_colors: DetectedColors,
    hair_layer_url: str | None,
    head_overlay_url: str | None,
    hairstyle_preview_url: str | None,
    auto_detect_shirts: bool,
):
    profile_png = generate_profile_image(
        profile_template_path=profile_path,
        character_profile=character_profile,
        hairstyle_style=hairstyle_style,
    )
    profile_size = _png_size(profile_png)
    metadata = {
        "success": True,
        "width": profile_size[0],
        "height": profile_size[1],
        "character_description": character_profile.description,
        "detected_colors": detected_colors.model_dump(),
        "hairstyle_detected": hairstyle_style,
        "hair_layer": hair_layer_url,
        "head_overlay": head_overlay_url,
        "hairstyle_preview": hairstyle_preview_url,
        "auto_detect_shirts": auto_detect_shirts,
        "profile_template": profile_path.name,
    }
    stored = sprite_storage.save_png(
        profile_png,
        metadata=metadata,
        filename_prefix="generated-profile",
    )
    return stored, profile_size


def _validate_processed_sprite_sheet(
    image_bytes: bytes,
    frame_size: int,
    columns: int,
    rows: int,
) -> dict[str, str]:
    with Image.open(BytesIO(image_bytes)).convert("RGBA") as image:
        expected_size = (frame_size * columns, frame_size * rows)
        if image.size != expected_size:
            raise SpritePostProcessingError("Generated sprite sheet has an invalid size after post-processing")

        alpha = np.array(image.getchannel("A"), dtype=np.uint8)
        visible_counts: list[int] = []
        for row in range(rows):
            for column in range(columns):
                frame_alpha = alpha[
                    row * frame_size : (row + 1) * frame_size,
                    column * frame_size : (column + 1) * frame_size,
                ]
                visible_counts.append(int((frame_alpha > 0).sum()))

    non_empty_frames = sum(1 for count in visible_counts if count >= 18)
    if non_empty_frames != columns * rows:
        raise SpritePostProcessingError("OpenAI output did not produce nine non-empty sprite frames")

    return {
        "expected_size": f"{frame_size * columns}x{frame_size * rows}",
        "non_empty_frames": str(non_empty_frames),
        "frame_visible_pixels": ",".join(str(count) for count in visible_counts),
    }


def _validate_openai_raw_layout(
    image_bytes: bytes,
    columns: int,
    rows: int,
) -> dict[str, str]:
    with Image.open(BytesIO(image_bytes)).convert("RGBA") as image:
        foreground_mask = _openai_foreground_mask(image)
        if int(foreground_mask.sum()) < 64:
            raise SpritePostProcessingError("OpenAI output did not contain enough visible pixels")

        row_coverage: list[float] = []
        for row in range(rows):
            top = round(image.height * row / rows)
            bottom = round(image.height * (row + 1) / rows)
            row_mask = foreground_mask[top:bottom, :]
            row_coverage.append(float(row_mask.mean()))

        column_coverage: list[float] = []
        for column in range(columns):
            left = round(image.width * column / columns)
            right = round(image.width * (column + 1) / columns)
            column_mask = foreground_mask[:, left:right]
            column_coverage.append(float(column_mask.mean()))

        cell_counts: list[int] = []
        for row in range(rows):
            top = round(image.height * row / rows)
            bottom = round(image.height * (row + 1) / rows)
            for column in range(columns):
                left = round(image.width * column / columns)
                right = round(image.width * (column + 1) / columns)
                cell_counts.append(int(foreground_mask[top:bottom, left:right].sum()))

        component_boxes = _foreground_component_boxes(
            foreground_mask,
            min_area=max(96, int(image.width * image.height * 0.006)),
        )

        minimum_cell_pixels = max(96, int(image.width * image.height * 0.003))
        non_empty_cells = sum(1 for count in cell_counts if count >= minimum_cell_pixels)
        row_min = min(row_coverage)
        column_min = min(column_coverage)

    allowed_component_counts = {columns * rows, columns}
    if len(component_boxes) not in allowed_component_counts:
        raise SpritePostProcessingError(
            "OpenAI output did not contain exactly nine separate character frames. "
            f"Detected {len(component_boxes)} foreground character components. "
            "Retry with the stricter prompt or disable the style reference."
        )
    if non_empty_cells != columns * rows:
        raise SpritePostProcessingError(
            "OpenAI output did not contain a complete 3x3 sprite layout. "
            f"Detected {non_empty_cells}/{columns * rows} populated cells. "
            "Retry with a stricter prompt or higher quality."
        )
    if row_min < 0.012 or column_min < 0.012:
        raise SpritePostProcessingError(
            "OpenAI output appears to be missing a row or column of sprite frames. "
            "Retry with a stricter prompt or higher quality."
        )

    return {
        "raw_size": f"{image.width}x{image.height}",
        "raw_foreground_components": str(len(component_boxes)),
        "raw_component_validation": "separate_frames"
        if len(component_boxes) == columns * rows
        else "merged_columns",
        "raw_foreground_boxes": ";".join(
            f"{x_min},{y_min},{x_max},{y_max}" for _, x_min, y_min, x_max, y_max in component_boxes
        ),
        "raw_non_empty_cells": str(non_empty_cells),
        "raw_cell_visible_pixels": ",".join(str(count) for count in cell_counts),
        "raw_row_coverage": ",".join(f"{coverage:.4f}" for coverage in row_coverage),
        "raw_column_coverage": ",".join(f"{coverage:.4f}" for coverage in column_coverage),
    }


def _openai_layout_retry_prompt(extra_prompt: str | None, failure_reason: str) -> str:
    strict_prompt = (
        "The previous generated image was rejected by automated validation: "
        f"{failure_reason}\n"
        "Retry as a strict asset-production task. Ignore any concept-sheet or turnaround-sheet layout. "
        "Do not create six frames, two rows, pose examples, labels, large margins, or a character lineup. "
        "Create exactly nine small full-body sprites arranged in a 3 columns x 3 rows grid. "
        "Every cell must contain one centered character frame. Row 1 must contain front views only. "
        "Row 2 must contain right-facing side views only. Row 3 must contain back views only. "
        "The output must be only the sprite sheet on transparent background."
    )
    if extra_prompt:
        return f"{extra_prompt.strip()}\n\n{strict_prompt}"
    return strict_prompt


def _openai_foreground_mask(image: Image.Image) -> np.ndarray:
    rgba = np.array(image, dtype=np.uint8)
    alpha = rgba[:, :, 3]
    if np.any(alpha < 220):
        return alpha > 32

    rgb_image = image.convert("RGB")
    rgb = np.array(rgb_image, dtype=np.int16)
    blurred = np.array(rgb_image.filter(ImageFilter.GaussianBlur(radius=28)), dtype=np.int16)
    local_contrast = np.linalg.norm(rgb - blurred, axis=2)
    foreground = local_contrast > 24

    height, width = foreground.shape
    edge = max(4, min(height, width) // 32)
    foreground[:edge, :] = False
    foreground[-edge:, :] = False
    foreground[:, :edge] = False
    foreground[:, -edge:] = False
    return foreground


def _foreground_component_boxes(mask: np.ndarray, min_area: int) -> list[tuple[int, int, int, int, int]]:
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

    return sorted(boxes, key=lambda box: (box[2], box[1]))


def _png_size(image_bytes: bytes) -> tuple[int, int]:
    from io import BytesIO

    from PIL import Image

    with Image.open(BytesIO(image_bytes)) as image:
        return image.size


def _stable_hairstyle_seed(
    image_bytes: bytes,
    style: str,
    hair_color: tuple[int, int, int],
    skin_tone: tuple[int, int, int],
) -> int:
    digest = hashlib.sha256()
    digest.update(image_bytes[:8192])
    digest.update(style.encode("utf-8"))
    digest.update(bytes(hair_color))
    digest.update(bytes(skin_tone))
    return int.from_bytes(digest.digest()[:4], "big")


def _hex_color(color: tuple[int, int, int]) -> str:
    return f"#{color[0]:02x}{color[1]:02x}{color[2]:02x}"


def _detected_colors(character_profile) -> DetectedColors:
    return DetectedColors(
        hair_color=_hex_color(character_profile.hair_color),
        skin_tone=_hex_color(character_profile.skin_tone),
        top_color=_hex_color(character_profile.top_color),
        inner_top_color=_hex_color(character_profile.inner_top_color),
        top_style=character_profile.top_style,
        bottom_color=_hex_color(character_profile.bottom_color),
        shoes_color=_hex_color(character_profile.shoes_color),
        accessory_colors=[_hex_color(color) for color in character_profile.accessory_colors],
        analysis_debug=character_profile.analysis_debug,
    )
