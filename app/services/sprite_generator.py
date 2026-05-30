from __future__ import annotations

from pathlib import Path

from app.config import Settings
from app.providers.ai_image_provider import build_provider
from app.providers.base import ProviderError, SpriteSheetProvider
from app.services.image_analyzer import CharacterProfile


class SpriteGenerationError(RuntimeError):
    """Raised when sprite generation fails."""


class SpriteGenerator:
    def __init__(self, settings: Settings, provider: SpriteSheetProvider | None = None) -> None:
        self.provider = provider or build_provider(settings.ai_image_provider, settings.ai_image_api_key)

    async def generate_sprite_sheet(
        self,
        input_image_bytes: bytes,
        reference_image_path: Path,
        character_profile: CharacterProfile,
        output_width: int = 96,
        output_height: int = 96,
        hair_layer_path: Path | None = None,
        head_overlay_path: Path | None = None,
    ) -> bytes:
        prompt = build_generation_prompt(character_profile.description)
        try:
            return await self.provider.generate_sprite_sheet(
                input_image_bytes=input_image_bytes,
                reference_image_path=reference_image_path,
                character_description=prompt,
                output_width=output_width,
                output_height=output_height,
                character_profile=character_profile,
                hair_layer_path=hair_layer_path,
                head_overlay_path=head_overlay_path,
            )
        except ProviderError as exc:
            raise SpriteGenerationError(str(exc)) from exc


def build_generation_prompt(character_description: str) -> str:
    return (
        "Create a 3x3 transparent PNG sprite sheet. Each tile is exactly 32x32 pixels. "
        "The full sheet is 96x96 pixels. Pixel art style. Cute small game character. "
        "Use the provided input character image for outfit, colors, hair, and body reference. "
        "Use reference-character.png for pixel-art style and proportions. Transparent background. "
        "No text. No border. No grid lines. No shadow outside the character. Consistent character "
        "design across all frames.\n\n"
        f"Character analysis: {character_description}\n\n"
        "Frame layout: Top row: front idle, front left foot step, front right foot step. "
        "Middle row: right idle, right foot step, left foot step. Bottom row: back idle, "
        "back left foot step, back right foot step. Make the sprite sheet suitable for Phaser.js."
    )
