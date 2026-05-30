from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from pathlib import PurePosixPath
from urllib.parse import urlparse

from PIL import Image, UnidentifiedImageError


SUPPORTED_CONTENT_TYPES = {"image/png", "image/jpeg", "image/webp"}
SUPPORTED_FORMATS = {"PNG", "JPEG", "WEBP"}
SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


class ImageDownloadError(RuntimeError):
    """Raised when the source image cannot be downloaded."""


class UnsupportedImageFormatError(RuntimeError):
    """Raised when the image type is not supported."""


class ImageTooLargeError(RuntimeError):
    """Raised when the downloaded image exceeds the configured limit."""


@dataclass(frozen=True)
class DownloadedImage:
    content: bytes
    content_type: str
    image_format: str
    source_url: str


def _extension_is_supported(url: str) -> bool:
    suffix = PurePosixPath(urlparse(url).path).suffix.lower()
    return not suffix or suffix in SUPPORTED_EXTENSIONS


async def download_image(image_url: str, max_size_bytes: int) -> DownloadedImage:
    if not _extension_is_supported(image_url):
        raise UnsupportedImageFormatError("Only PNG, JPG, JPEG, and WEBP images are supported")

    try:
        import httpx
    except ImportError as exc:  # pragma: no cover - depends on runtime install.
        raise ImageDownloadError("httpx is not installed. Run pip install -r requirements.txt") from exc

    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=20.0) as client:
            async with client.stream("GET", image_url, headers={"Accept": "image/*"}) as response:
                if response.status_code >= 400:
                    raise ImageDownloadError(f"Image download failed with HTTP {response.status_code}")

                content_type = response.headers.get("content-type", "").split(";")[0].strip().lower()
                if content_type and content_type not in SUPPORTED_CONTENT_TYPES:
                    raise UnsupportedImageFormatError("Downloaded URL did not return a supported image type")

                content_length = response.headers.get("content-length")
                if content_length and int(content_length) > max_size_bytes:
                    raise ImageTooLargeError("Image exceeds the configured size limit")

                chunks: list[bytes] = []
                total_bytes = 0
                async for chunk in response.aiter_bytes():
                    total_bytes += len(chunk)
                    if total_bytes > max_size_bytes:
                        raise ImageTooLargeError("Image exceeds the configured size limit")
                    chunks.append(chunk)
    except (ImageDownloadError, UnsupportedImageFormatError, ImageTooLargeError):
        raise
    except Exception as exc:
        raise ImageDownloadError("Image download failed") from exc

    content = b"".join(chunks)
    if not content:
        raise ImageDownloadError("Downloaded image was empty")

    try:
        image = Image.open(BytesIO(content))
        image.verify()
    except (UnidentifiedImageError, OSError) as exc:
        raise UnsupportedImageFormatError("Downloaded file is not a valid supported image") from exc

    image_format = (image.format or "").upper()
    if image_format not in SUPPORTED_FORMATS:
        raise UnsupportedImageFormatError("Downloaded file is not PNG, JPG, JPEG, or WEBP")

    return DownloadedImage(
        content=content,
        content_type=content_type or f"image/{image_format.lower()}",
        image_format=image_format,
        source_url=image_url,
    )
