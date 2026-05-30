# ComfyUI Sprite Workflow

Use this folder for ComfyUI API-format workflow JSON files used by `/api/generate-sprite-with-ai` when `backend` is `comfyui`.

The workflow should contain the real generation nodes:

- checkpoint / model loader
- ControlNet using `reference-character.png` as pose/layout control
- IP-Adapter or equivalent image-reference node using the source person image
- optional style/reference image conditioning using `sample-detailed-version.png`
- optional pixel-art LoRA
- sampler, VAE decode, and Save Image

Export the workflow in ComfyUI API format, then replace the relevant node inputs with these placeholders:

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

Recommended mapping:

- `${SOURCE_IMAGE}`: Load Image input for the uploaded source person.
- `${REFERENCE_IMAGE}` or `${CONTROL_IMAGE}`: Load Image input for `reference-character.png`.
- `${STYLE_REFERENCE_IMAGE}`: Load Image input for `sample-detailed-version.png`.
- `${CHECKPOINT}`: Checkpoint filename in your ComfyUI checkpoint folder.
- `${CONTROLNET}`: ControlNet filename in your ComfyUI controlnet folder.
- `${PIXEL_ART_LORA}`: LoRA filename in your ComfyUI LoRA folder.
- `${PROMPT}`: Positive prompt text.
- `${NEGATIVE_PROMPT}`: Negative prompt text.
- `${SEED}`: Sampler seed.

Set `.env`:

```env
AI_SPRITE_BACKEND=comfyui
COMFYUI_BASE_URL=http://127.0.0.1:8188
COMFYUI_WORKFLOW_PATH=workflows/sprite-controlnet-ipadapter-lora.json
COMFYUI_CHECKPOINT=your-checkpoint.safetensors
COMFYUI_CONTROLNET=your-controlnet.safetensors
COMFYUI_PIXEL_ART_LORA=your-pixel-art-lora.safetensors
```

The included `sprite-controlnet-ipadapter-lora.json` is a starter workflow. It uses standard Checkpoint, LoRA, ControlNet, sampler, VAE, and Save Image nodes. It loads the source and style-reference images, but it does not wire IP-Adapter nodes because IP-Adapter custom-node class names differ across ComfyUI installs. After installing your preferred IP-Adapter node package, open/export the workflow from ComfyUI and connect `${SOURCE_IMAGE}` and `${STYLE_REFERENCE_IMAGE}` to those nodes.
