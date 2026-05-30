from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from uuid import uuid4

from app.config import Settings


class StorageError(RuntimeError):
    """Raised when generated output cannot be saved."""


@dataclass(frozen=True)
class StoredSprite:
    filename: str
    path: Path
    url: str


class SpriteStorage:
    def __init__(self, settings: Settings) -> None:
        self.output_dir = settings.output_dir
        self.settings = settings

    def save_png(
        self,
        image_bytes: bytes,
        metadata: dict[str, Any] | None = None,
        filename_prefix: str = "generated-sprite",
        file_id: str | None = None,
    ) -> StoredSprite:
        try:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            safe_prefix = "".join(
                character if character.isalnum() or character in {"-", "_"} else "-"
                for character in filename_prefix
            ).strip("-") or "generated-sprite"
            filename = f"{safe_prefix}-{file_id or uuid4().hex}.png"
            path = self.output_dir / filename
            path.write_bytes(image_bytes)
            if metadata is not None:
                metadata_path = path.with_suffix(".json")
                metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        except OSError as exc:
            raise StorageError("Generated PNG could not be saved") from exc

        return StoredSprite(filename=filename, path=path, url=self.settings.output_url_for(filename))
