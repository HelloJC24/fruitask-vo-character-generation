from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - dependency is declared for runtime installs.
    load_dotenv = None


BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent


def _resolve_app_path(raw_value: str, default: str) -> Path:
    raw_path = Path(raw_value or default)
    if raw_path.is_absolute():
        return raw_path
    return BASE_DIR / raw_path


def _env_int(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if not raw_value:
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer") from exc


def _env_float(name: str, default: float) -> float:
    raw_value = os.getenv(name)
    if not raw_value:
        return default
    try:
        return float(raw_value)
    except ValueError as exc:
        raise ValueError(f"{name} must be a number") from exc


def _resolve_optional_project_path(raw_value: str | None) -> Path | None:
    if not raw_value:
        return None
    raw_path = Path(raw_value)
    if raw_path.is_absolute():
        return raw_path
    return (PROJECT_ROOT / raw_path).resolve()


@dataclass(frozen=True)
class Settings:
    ai_image_provider: str
    ai_sprite_backend: str
    ai_image_api_key: str | None
    openai_api_key: str | None
    openai_image_model: str
    openai_image_size: str
    openai_image_quality: str
    openai_request_timeout_seconds: int
    comfyui_base_url: str
    comfyui_workflow_path: Path | None
    comfyui_timeout_seconds: int
    comfyui_poll_interval_seconds: float
    comfyui_checkpoint: str | None
    comfyui_controlnet: str | None
    comfyui_pixel_art_lora: str | None
    output_base_url: str
    max_image_size_mb: int
    output_dir: Path
    reference_image_path: Path
    profile_image_path: Path
    static_dir: Path

    @property
    def max_image_size_bytes(self) -> int:
        return self.max_image_size_mb * 1024 * 1024

    def output_url_for(self, filename: str) -> str:
        base_url = self.output_base_url.rstrip("/")
        if not base_url:
            return f"/outputs/{filename}"
        if base_url.endswith("/outputs"):
            return f"{base_url}/{filename}"
        return f"{base_url}/outputs/{filename}"


@lru_cache
def get_settings() -> Settings:
    if load_dotenv is not None:
        load_dotenv(PROJECT_ROOT / ".env")

    return Settings(
        ai_image_provider=os.getenv("AI_IMAGE_PROVIDER", "procedural").strip() or "procedural",
        ai_sprite_backend=os.getenv("AI_SPRITE_BACKEND", "openai").strip().lower() or "openai",
        ai_image_api_key=os.getenv("AI_IMAGE_API_KEY") or None,
        openai_api_key=os.getenv("OPENAI_API_KEY") or os.getenv("AI_IMAGE_API_KEY") or None,
        openai_image_model=os.getenv("OPENAI_IMAGE_MODEL", "gpt-image-1").strip() or "gpt-image-1",
        openai_image_size=os.getenv("OPENAI_IMAGE_SIZE", "1024x1024").strip() or "1024x1024",
        openai_image_quality=os.getenv("OPENAI_IMAGE_QUALITY", "low").strip() or "low",
        openai_request_timeout_seconds=_env_int("OPENAI_REQUEST_TIMEOUT_SECONDS", 120),
        comfyui_base_url=os.getenv("COMFYUI_BASE_URL", "http://127.0.0.1:8188").strip().rstrip("/")
        or "http://127.0.0.1:8188",
        comfyui_workflow_path=_resolve_optional_project_path(
            os.getenv("COMFYUI_WORKFLOW_PATH") or "workflows/sprite-controlnet-ipadapter-lora.json"
        ),
        comfyui_timeout_seconds=_env_int("COMFYUI_TIMEOUT_SECONDS", 300),
        comfyui_poll_interval_seconds=_env_float("COMFYUI_POLL_INTERVAL_SECONDS", 1.0),
        comfyui_checkpoint=(os.getenv("COMFYUI_CHECKPOINT") or "").strip() or None,
        comfyui_controlnet=(os.getenv("COMFYUI_CONTROLNET") or "").strip() or None,
        comfyui_pixel_art_lora=(os.getenv("COMFYUI_PIXEL_ART_LORA") or "").strip() or None,
        output_base_url=os.getenv("OUTPUT_BASE_URL", "").strip(),
        max_image_size_mb=_env_int("MAX_IMAGE_SIZE_MB", 10),
        output_dir=_resolve_app_path(os.getenv("OUTPUT_DIR", "outputs"), "outputs"),
        reference_image_path=_resolve_app_path(
            os.getenv("REFERENCE_IMAGE_PATH", "static/reference-character.png"),
            "static/reference-character.png",
        ),
        profile_image_path=(PROJECT_ROOT / os.getenv("PROFILE_IMAGE_PATH", "profile.png")).resolve(),
        static_dir=BASE_DIR / "static",
    )
