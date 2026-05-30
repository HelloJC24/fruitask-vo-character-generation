You are a senior Python backend developer and AI image-processing engineer.

Build a Python API that accepts a full-body character image URL and generates a Phaser.js-ready PNG pixel-art sprite sheet.

The output must be a single transparent PNG sprite sheet with:
- 9 frames total
- Each frame exactly 32x32 pixels
- Layout: 3 columns x 3 rows
- Final PNG size: 96x96 pixels
- Transparent background
- Pixelated style
- No extra padding, borders, labels, text, or background
- Ready to be loaded directly in Phaser.js using frameWidth: 32 and frameHeight: 32

The user already provides a style reference image named:

reference-character.png

Use this file as the visual style reference for:
- Pixel-art look
- Character proportions
- Sprite scale
- Shading style
- Face/body simplicity
- Overall cute game-character style

The API user will provide only an image URL of a full-body person or character. The system should analyze the input image, especially:
- Main clothing colors
- Hair color
- Skin tone
- Shoes color
- General body silhouette
- Accessories if visible
- Overall outfit design

Then generate a new pixel-art sprite sheet based on that input character while following the style of reference-character.png.

Sprite sheet frame order must be:

Row 1: Front-facing movement
1. Character facing front idle
2. Character facing front, left foot step
3. Character facing front, right foot step

Row 2: Right-facing movement
4. Character idle facing right
5. Character walking right, right foot step
6. Character walking right, left foot step

Row 3: Back-facing movement
7. Character back idle view
8. Character walking back, left foot step
9. Character walking back, right foot step

Important:
- The sprite must look consistent across all 9 frames.
- Same outfit, colors, hair, proportions, and style across all frames.
- The character should be centered in each 32x32 frame.
- Feet and body movement should be readable but simple.
- Use a limited pixel-art color palette.
- Avoid blurry, painterly, realistic, or high-resolution details.
- Use nearest-neighbor resizing only.
- Preserve crisp pixels.
- Final output must be a downloadable PNG.

Recommended technology stack:
- Python 3.11+
- FastAPI
- Uvicorn / Gunicorn
- Pillow for PNG processing
- OpenCV or NumPy for image analysis
- rembg or similar background-removal library, optional
- scikit-learn or custom color clustering for palette extraction
- httpx or requests for downloading the input image
- Pydantic for request/response validation
- python-dotenv for environment variables
- Optional AI image provider adapter for generating the sprite sheet
- Local storage or temporary file storage for generated PNG files

API requirements:

Create endpoint:

POST /api/generate-sprite

Request body:

{
  "image_url": "https://example.com/full-body-character.png",
  "reference_image": "reference-character.png",
  "frame_size": 32,
  "columns": 3,
  "rows": 3
}

Default values:
- frame_size = 32
- columns = 3
- rows = 3
- reference_image = "reference-character.png"

Response:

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
  }
}

Processing flow:

1. Validate request
- Confirm image_url is present.
- Confirm URL is valid.
- Reject unsupported file types.
- Limit file size to avoid abuse.
- Accept PNG, JPG, JPEG, and WEBP.

2. Download image
- Download the image from image_url.
- Store temporarily.
- Convert to RGBA.

3. Analyze image
- Detect dominant colors.
- Extract approximate palette:
  - skin tone
  - hair color
  - shirt/top color
  - pants/bottom color
  - shoes color
  - accessory colors
- Remove or ignore background colors where possible.
- Produce a compact character description from visual analysis.

Example internal character description:

"The character has black hair, light-medium skin tone, white shirt, dark blue pants, and black shoes. Keep these colors consistent across all animation frames."

4. Prepare AI generation prompt

Use the input image analysis and reference-character.png to generate a 3x3 pixel-art sprite sheet.

The generation prompt should strongly specify:

"Create a 3x3 transparent PNG sprite sheet. Each tile is exactly 32x32 pixels. The full sheet is 96x96 pixels. Pixel art style. Cute small game character. Use the provided input character image for outfit, colors, hair, and body reference. Use reference-character.png for pixel-art style and proportions. Transparent background. No text. No border. No grid lines. No shadow outside the character. Consistent character design across all frames.

Frame layout:
Top row: front idle, front left foot step, front right foot step.
Middle row: right idle, right foot step, left foot step.
Bottom row: back idle, back left foot step, back right foot step.

Make the sprite sheet suitable for Phaser.js."

5. Generate image
- Use an AI image generation/editing provider through a clean provider adapter.
- Do not hardcode provider logic directly inside the route.
- Create an interface like:

generate_sprite_sheet(
  input_image_bytes,
  reference_image_path,
  character_description,
  output_width=96,
  output_height=96
)

- The provider should return an image file or image bytes.

6. Post-process generated image
Use Pillow to enforce final output rules:
- Convert to RGBA.
- Resize/crop/pad to exactly 96x96.
- Use nearest-neighbor scaling only.
- Split into 9 frames.
- Ensure each frame is exactly 32x32.
- Recombine into a clean 96x96 PNG.
- Preserve transparent background.
- Quantize colors to a limited pixel-art palette, around 24 to 48 colors.
- Remove accidental background if near-transparent or solid.
- Do not blur.
- Do not anti-alias.

7. Save output
- Save final PNG to /outputs.
- Filename format:
  generated-sprite-{uuid}.png

8. Return JSON response
- Return the output PNG URL.
- Return Phaser.js frame metadata.
- Return frame size and sheet size.

9. Add health endpoint

GET /health

Response:

{
  "status": "ok"
}

10. Add Phaser usage example in README

Example Phaser loading code:

this.load.spritesheet('character', '/outputs/generated-sprite-xxxx.png', {
  frameWidth: 32,
  frameHeight: 32
});

Example animations:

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

Project structure:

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

Environment variables:

AI_IMAGE_PROVIDER=
AI_IMAGE_API_KEY=
OUTPUT_BASE_URL=
MAX_IMAGE_SIZE_MB=10
OUTPUT_DIR=outputs
REFERENCE_IMAGE_PATH=static/reference-character.png

Acceptance criteria:
- API starts successfully with uvicorn.
- /health returns status ok.
- POST /api/generate-sprite accepts an image_url.
- API generates a PNG file.
- Final PNG is exactly 96x96.
- Each frame is exactly 32x32.
- Output has transparent background.
- Sprite layout follows the required 3x3 order.
- Output can be loaded in Phaser.js using frameWidth 32 and frameHeight 32.
- Generated character visually follows the uploaded image colors and outfit.
- Generated character visually follows reference-character.png pixel-art style.
- README includes setup instructions, API usage, and Phaser example.

Also include error handling for:
- Invalid URL
- Failed image download
- Unsupported image format
- Image too large
- Missing reference-character.png
- AI provider failure
- Invalid generated image size
- Post-processing failure

Use clean, production-ready code with comments where useful.