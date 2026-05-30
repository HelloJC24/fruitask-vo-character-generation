# 2D Character Sprite Generator API

Python/FastAPI service that accepts a full-body character image URL and returns a Phaser.js-ready 3x3 transparent PNG sprite sheet.

The generated sheet is always:

- 96x96 pixels
- 9 frames total
- 3 columns x 3 rows
- 32x32 pixels per frame
- transparent PNG
- suitable for Phaser.js `frameWidth: 32` and `frameHeight: 32`

## Project Structure

```text
app/
  main.py
  config.py
  models/
    requests.py
    responses.py
  services/
    image_downloader.py
    image_analyzer.py
    sprite_generator.py
    sprite_postprocessor.py
    storage.py
  providers/
    base.py
    ai_image_provider.py
  static/
    reference-character.png
  outputs/
requirements.txt
.env.example
README.md
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
```

The first parser-backed run downloads the FASHN Human Parser model weights from Hugging Face. This is expected and can take time.

Start the API:

```bash
uvicorn app.main:app --reload
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Expected response:

```json
{
  "status": "ok"
}
```

## Configuration

```env
AI_IMAGE_PROVIDER=procedural
AI_SPRITE_BACKEND=openai
AI_IMAGE_API_KEY=
OPENAI_API_KEY=
OPENAI_IMAGE_MODEL=gpt-image-1
OPENAI_IMAGE_SIZE=1024x1024
OPENAI_IMAGE_QUALITY=low
OPENAI_REQUEST_TIMEOUT_SECONDS=120
COMFYUI_BASE_URL=http://127.0.0.1:8188
COMFYUI_WORKFLOW_PATH=workflows/sprite-controlnet-ipadapter-lora.json
COMFYUI_TIMEOUT_SECONDS=300
COMFYUI_POLL_INTERVAL_SECONDS=1.0
COMFYUI_CHECKPOINT=
COMFYUI_CONTROLNET=
COMFYUI_PIXEL_ART_LORA=
OUTPUT_BASE_URL=
MAX_IMAGE_SIZE_MB=10
OUTPUT_DIR=outputs
REFERENCE_IMAGE_PATH=static/reference-character.png
PROFILE_IMAGE_PATH=profile.png
HUMAN_PARSER_PROVIDER=fashn
ALLOW_HEURISTIC_ANALYZER_FALLBACK=false
```

`AI_IMAGE_PROVIDER=procedural` uses the built-in deterministic pixel-art provider. It analyzes the source image colors and renders a clean local sprite sheet using `app/static/reference-character.png` as the style/proportion reference.

`/api/generate-sprite-with-ai` uses `OPENAI_API_KEY` or `AI_IMAGE_API_KEY` with the OpenAI Images API. Keep `OPENAI_IMAGE_QUALITY=low` while testing to reduce cost, then move to `medium` or `high` only for final attempts.

Set `AI_SPRITE_BACKEND=comfyui` or pass `"backend": "comfyui"` to `/api/generate-sprite-with-ai` to use a local ComfyUI workflow instead. The workflow should contain your ControlNet, IP-Adapter/reference-image, and pixel-art LoRA nodes. This API uploads the source image, `reference-character.png`, and optional `sample-detailed-version.png`, fills workflow placeholders, queues the prompt through ComfyUI, then post-processes the returned image back to the strict Phaser sheet.

`HUMAN_PARSER_PROVIDER=fashn` enables segmentation-backed color extraction. The parser segments the input person into body-part and clothing masks, then extracts:

- `hair_color` from the `hair` mask
- `skin_tone` from the `face` mask
- `top_color` from the `top` mask
- `bottom_color` from the `pants` mask
- `shoes_color` from the `feet` mask

With `ALLOW_HEURISTIC_ANALYZER_FALLBACK=false`, parser failure stops the request instead of generating a bad-color sprite. Set it to `true` only if you want the older approximate analyzer to run when the parser is unavailable.

Each generated PNG also gets a matching `.json` metadata file in `app/outputs` with the detected colors, parser/debug fields, and frame metadata.

To connect a real image-generation provider, implement the provider-specific API call in `app/providers/ai_image_provider.py` behind the existing `SpriteSheetProvider` interface.

## Generate A Sprite

```bash
curl -X POST http://127.0.0.1:8000/api/generate-sprite ^
  -H "Content-Type: application/json" ^
  -d "{\"image_url\":\"https://example.com/full-body-character.png\"}"
```

Full request body:

```json
{
  "image_url": "https://example.com/full-body-character.png",
  "reference_image": "reference-character.png",
  "hairstyle_detect": true,
  "generate_profile": true,
  "auto_detect_shirts": true,
  "profile_image": "profile.png",
  "hair_layer": "/outputs/hair-style-hair-2-short.png",
  "head_overlay": null,
  "frame_size": 32,
  "columns": 3,
  "rows": 3
}
```

`hairstyle_detect`, `generate_profile`, `auto_detect_shirts`, `hair_layer`, and `head_overlay` are optional. When `hairstyle_detect` is `true` and no `hair_layer` is supplied, the API detects the input hairstyle, generates an aligned hair layer, and applies it automatically. When `generate_profile` is `true`, the API also creates a profile image from `profile.png` using the same detected hair, skin, top, inner shirt, pants, shoes, and hairstyle information. When `auto_detect_shirts` is `true`, the API detects whether the top is a plain shirt, short sleeve, long sleeve, open jacket, or suit; plain/sleeve styles reuse the shirt color for the reference template's inner-shirt area instead of forcing a jacket/inner-shirt split.

Example response:

```json
{
  "success": true,
  "sprite_sheet_url": "/outputs/generated-sprite-xxxx.png",
  "width": 96,
  "height": 96,
  "frame_width": 32,
  "frame_height": 32,
  "frames": [
    { "name": "front_idle", "x": 0, "y": 0, "w": 32, "h": 32 },
    { "name": "front_walk_left", "x": 32, "y": 0, "w": 32, "h": 32 },
    { "name": "front_walk_right", "x": 64, "y": 0, "w": 32, "h": 32 },
    { "name": "right_idle", "x": 0, "y": 32, "w": 32, "h": 32 },
    { "name": "right_walk_right", "x": 32, "y": 32, "w": 32, "h": 32 },
    { "name": "right_walk_left", "x": 64, "y": 32, "w": 32, "h": 32 },
    { "name": "back_idle", "x": 0, "y": 64, "w": 32, "h": 32 },
    { "name": "back_walk_left", "x": 32, "y": 64, "w": 32, "h": 32 },
    { "name": "back_walk_right", "x": 64, "y": 64, "w": 32, "h": 32 }
  ],
  "phaser_config": {
    "frameWidth": 32,
    "frameHeight": 32
  },
  "character_description": "The character has black hair (#12100e), medium skin tone (#b9825a), a red top (#dc2323), blue bottoms (#234bb4), and black shoes (#191414). Keep these colors and outfit areas consistent across all frames.",
  "detected_colors": {
    "hair_color": "#12100e",
    "skin_tone": "#b9825a",
    "top_color": "#dc2323",
    "inner_top_color": "#dc2323",
    "top_style": "plain_tshirt",
    "bottom_color": "#234bb4",
    "shoes_color": "#191414",
    "accessory_colors": [],
    "analysis_debug": {
      "analysis_provider": "human_parser",
      "human_parser_provider": "fashn",
      "hair_mask_pixels": "682",
      "hair_source_labels": "hair",
      "skin_source_labels": "face",
      "top_source_labels": "top",
      "bottom_source_labels": "pants",
      "shoes_source_labels": "feet"
    }
  },
  "hairstyle_detected": "messy",
  "hair_layer_url": "/outputs/hair-style-hair-auto-xxxx-messy.png",
  "hairstyle_preview_url": "/outputs/hair-preview-hair-auto-xxxx-messy.png",
  "head_overlay_url": null,
  "profile_url": "/outputs/generated-profile-xxxx.png",
  "profile_width": 604,
  "profile_height": 512
}
```

## Generate A Detailed Sprite With AI

This endpoint keeps `/api/generate-sprite` unchanged. It uses an AI image backend as a draft sprite artist, then post-processes the result back to the strict Phaser sheet:

- 96x96 PNG
- 3 columns x 3 rows
- 32x32 frames
- frame metadata compatible with Phaser

It also stores the raw AI output when `keep_raw_output` is `true`, so you can compare what the backend generated before local normalization.

```bash
curl -X POST http://127.0.0.1:8000/api/generate-sprite-with-ai ^
  -H "Content-Type: application/json" ^
  -d "{\"image_url\":\"https://example.com/full-body-character.png\",\"auto_detect_shirts\":true}"
```

Request body:

```json
{
  "image_url": "https://example.com/full-body-character.png",
  "backend": "openai",
  "reference_image": "reference-character.png",
  "style_reference_image": "sample-detailed-version.png",
  "auto_detect_shirts": true,
  "quality": "low",
  "extra_prompt": null,
  "negative_prompt": null,
  "checkpoint": null,
  "controlnet": null,
  "pixel_art_lora": null,
  "seed": null,
  "retry_on_layout_failure": true,
  "keep_raw_output": true,
  "frame_size": 32,
  "columns": 3,
  "rows": 3
}
```

`style_reference_image` is optional. It can point to a PNG/JPG/WEBP filename in the project root or `app/static`; use `sample-detailed-version.png` to guide the higher-detail pixel-art look without changing the required 3x3 layout.

When `retry_on_layout_failure` is `true`, the OpenAI backend automatically retries once without the detailed style reference if validation detects the common concept-sheet failure mode, such as a 6-frame or 2-row output.

For the ComfyUI backend, set:

```env
AI_SPRITE_BACKEND=comfyui
COMFYUI_BASE_URL=http://127.0.0.1:8188
COMFYUI_WORKFLOW_PATH=workflows/sprite-controlnet-ipadapter-lora.json
COMFYUI_CHECKPOINT=your-checkpoint.safetensors
COMFYUI_CONTROLNET=your-controlnet.safetensors
COMFYUI_PIXEL_ART_LORA=your-pixel-art-lora.safetensors
```

If these names are blank, the API tries to auto-select the first matching checkpoint, ControlNet, and LoRA reported by ComfyUI. To inspect the exact names available in your local ComfyUI install, start ComfyUI and call:

```bash
curl http://127.0.0.1:8000/api/comfyui-models
```

The included `workflows/sprite-controlnet-ipadapter-lora.json` is a starter API workflow using standard Checkpoint, LoRA, ControlNet, sampler, VAE, and Save Image nodes. It also loads the source/style images so you can wire them into IP-Adapter nodes after exporting from your own ComfyUI install. Exact IP-Adapter node names differ by custom-node package, so the project does not hardcode those nodes into the starter file.

The ComfyUI workflow JSON can contain these placeholders anywhere in the workflow:

```text
${PROMPT}
${NEGATIVE_PROMPT}
${SOURCE_IMAGE}
${REFERENCE_IMAGE}
${CONTROL_IMAGE}
${STYLE_REFERENCE_IMAGE}
${CHECKPOINT}
${CONTROLNET}
${PIXEL_ART_LORA}
${SEED}
${WIDTH}
${HEIGHT}
${FRAME_SIZE}
${COLUMNS}
${ROWS}
```

Use `${SOURCE_IMAGE}` for the uploaded input person image, `${REFERENCE_IMAGE}` or `${CONTROL_IMAGE}` for `reference-character.png` pose/layout control, and `${STYLE_REFERENCE_IMAGE}` for `sample-detailed-version.png` style/detail guidance.

Response fields match `/api/generate-sprite` and additionally include:

```json
{
  "generation_mode": "openai_detailed",
  "ai_model": "gpt-image-1 or comfyui:workflow-name",
  "ai_quality": "low or workflow",
  "raw_sprite_sheet_url": "/outputs/openai-raw-sprite-xxxx.png",
  "validation_debug": {
    "expected_size": "96x96",
    "non_empty_frames": "9",
    "frame_visible_pixels": "..."
  }
}
```

## Generate A Sprite From Custom Layers

Use this endpoint when you want deterministic layer compositing instead of AI image generation or the single full reference sheet. It analyzes the input image colors, recolors your puzzle-piece reference layers, then overlays them into one strict `96x96` Phaser sprite sheet.

Default layer files:

```text
reference-skintone.png
reference-tshirt.png
reference-pants.png
reference-shoes.png
```

Each layer must be a transparent `96x96` PNG aligned to the same `3 x 3` / `32x32` frame grid.

```bash
curl -X POST http://127.0.0.1:8000/api/generate-sprite-with-custom ^
  -H "Content-Type: application/json" ^
  -d "{\"image_url\":\"https://example.com/full-body-character.png\",\"auto_detect_shirts\":true}"
```

Request body:

```json
{
  "image_url": "https://example.com/full-body-character.png",
  "skintone_reference": "reference-skintone.png",
  "tshirt_reference": "reference-tshirt.png",
  "pants_reference": "reference-pants.png",
  "shoes_reference": "reference-shoes.png",
  "auto_detect_shirts": true,
  "frame_size": 32,
  "columns": 3,
  "rows": 3
}
```

This version does not generate or overlay a hairstyle. It keeps the head details from `reference-skintone.png`, while recoloring detected skin, shirt, pants, and shoes.

## Generate A Profile Image

Use this when you only need the profile thumbnail/avatar and not the 3x3 sprite sheet.

```bash
curl -X POST http://127.0.0.1:8000/api/generate-profile ^
  -H "Content-Type: application/json" ^
  -d "{\"image_url\":\"https://example.com/full-body-character.png\",\"hairstyle_detect\":true}"
```

Request body:

```json
{
  "image_url": "https://example.com/full-body-character.png",
  "reference_image": "reference-character.png",
  "profile_image": "profile.png",
  "hairstyle_detect": true,
  "auto_detect_shirts": true,
  "hair_layer": null,
  "head_overlay": null
}
```

Response:

```json
{
  "success": true,
  "profile_url": "/outputs/generated-profile-xxxx.png",
  "width": 604,
  "height": 512,
  "character_description": "The character has black hair (#12100e), medium skin tone (#b9825a), a red top (#dc2323), blue bottoms (#234bb4), and black shoes (#191414). Keep these colors and outfit areas consistent across all frames.",
  "detected_colors": {
    "hair_color": "#12100e",
    "skin_tone": "#b9825a",
    "top_color": "#dc2323",
    "inner_top_color": "#dc2323",
    "top_style": "plain_tshirt",
    "bottom_color": "#234bb4",
    "shoes_color": "#191414",
    "accessory_colors": [],
    "analysis_debug": {
      "analysis_provider": "human_parser"
    }
  },
  "hairstyle_detected": "short",
  "hair_layer_url": "/outputs/hair-style-hair-auto-xxxx-short.png",
  "hairstyle_preview_url": "/outputs/hair-preview-hair-auto-xxxx-short.png",
  "head_overlay_url": null
}
```

## Generate A Hairstyle Layer

```bash
curl -X POST http://127.0.0.1:8000/api/generate-hairstyle ^
  -H "Content-Type: application/json" ^
  -d "{\"style\":\"random\",\"gender\":\"male\",\"seed\":1234}"
```

Request body:

```json
{
  "style": "random",
  "gender": "male",
  "seed": 1234,
  "hair_color": "#3a2418",
  "skin_tone": "#d3896a",
  "reference_image": "reference-character.png"
}
```

Supported styles are `random`, `bangs`, `short`, `messy`, `side_part`, `bald`, `bob`, `long`, and `ponytail`.

Response:

```json
{
  "success": true,
  "hair_style_id": "hair-2-short",
  "style": "short",
  "gender": "male",
  "seed": 2,
  "hair_layer_url": "/outputs/hair-style-hair-2-short.png",
  "preview_url": "/outputs/hair-preview-hair-2-short.png",
  "head_overlay_url": null,
  "width": 96,
  "height": 96,
  "frame_width": 32,
  "frame_height": 32,
  "frames": [
    { "name": "front_idle", "x": 0, "y": 0, "w": 32, "h": 32 },
    { "name": "front_walk_left", "x": 32, "y": 0, "w": 32, "h": 32 },
    { "name": "front_walk_right", "x": 64, "y": 0, "w": 32, "h": 32 },
    { "name": "right_idle", "x": 0, "y": 32, "w": 32, "h": 32 },
    { "name": "right_walk_right", "x": 32, "y": 32, "w": 32, "h": 32 },
    { "name": "right_walk_left", "x": 64, "y": 32, "w": 32, "h": 32 },
    { "name": "back_idle", "x": 0, "y": 64, "w": 32, "h": 32 },
    { "name": "back_walk_left", "x": 32, "y": 64, "w": 32, "h": 32 },
    { "name": "back_walk_right", "x": 64, "y": 64, "w": 32, "h": 32 }
  ],
  "reference_image": "reference-character.png"
}
```

To use that hairstyle in sprite generation:

```json
{
  "image_url": "https://example.com/full-body-character.png",
  "hair_layer": "/outputs/hair-style-hair-2-short.png"
}
```

For `bald`, also pass the returned `head_overlay_url` as `head_overlay`.

## Phaser Usage

```js
this.load.spritesheet('character', '/outputs/generated-sprite-xxxx.png', {
  frameWidth: 32,
  frameHeight: 32
});
```

```js
this.anims.create({
  key: 'walk-front',
  frames: this.anims.generateFrameNumbers('character', { frames: [0, 1, 2] }),
  frameRate: 6,
  repeat: -1
});

this.anims.create({
  key: 'walk-right',
  frames: this.anims.generateFrameNumbers('character', { frames: [3, 4, 5] }),
  frameRate: 6,
  repeat: -1
});

this.anims.create({
  key: 'walk-back',
  frames: this.anims.generateFrameNumbers('character', { frames: [6, 7, 8] }),
  frameRate: 6,
  repeat: -1
});
```

## Error Handling

The API returns structured HTTP errors for:

- invalid URL
- failed image download
- unsupported image format
- image too large
- missing `reference-character.png`
- provider failure
- invalid generated image data
- post-processing failure

Supported input formats are PNG, JPG, JPEG, and WEBP.
