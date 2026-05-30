from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from app.services.image_analyzer import CharacterProfile


class ProviderError(RuntimeError):
    """Raised when a sprite provider cannot produce an image."""


class SpriteSheetProvider(ABC):
    @abstractmethod
    async def generate_sprite_sheet(
        self,
        input_image_bytes: bytes,
        reference_image_path: Path,
        character_description: str,
        output_width: int = 96,
        output_height: int = 96,
        character_profile: CharacterProfile | None = None,
        hair_layer_path: Path | None = None,
        head_overlay_path: Path | None = None,
    ) -> bytes:
        """Return PNG bytes for a generated sprite sheet."""
