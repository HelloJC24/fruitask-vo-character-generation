from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PIL import Image


class HumanParserError(RuntimeError):
    """Raised when a configured human parser cannot run."""


@dataclass(frozen=True)
class HumanParseResult:
    segmentation: np.ndarray
    labels_to_ids: dict[str, int]
    provider: str


DEFAULT_FASHN_LABELS_TO_IDS = {
    "background": 0,
    "face": 1,
    "hair": 2,
    "top": 3,
    "dress": 4,
    "skirt": 5,
    "pants": 6,
    "belt": 7,
    "bag": 8,
    "hat": 9,
    "scarf": 10,
    "glasses": 11,
    "arms": 12,
    "hands": 13,
    "legs": 14,
    "feet": 15,
    "torso": 16,
    "jewelry": 17,
}


def parse_human(image: Image.Image) -> tuple[HumanParseResult | None, str | None]:
    provider = os.getenv("HUMAN_PARSER_PROVIDER", "fashn").strip().lower()
    if provider in {"", "none", "disabled", "off", "heuristic"}:
        return None, "human parser disabled"
    if provider not in {"fashn", "auto"}:
        return None, f"unsupported HUMAN_PARSER_PROVIDER={provider!r}"

    try:
        parser, labels_to_ids = _get_fashn_parser()
        rgb_image = image.convert("RGB")
        segmentation = parser.predict(rgb_image)
    except Exception as exc:
        return None, f"fashn parser unavailable: {exc}"

    segmentation_array = np.asarray(segmentation)
    if segmentation_array.ndim != 2:
        return None, "fashn parser returned an invalid segmentation shape"

    expected_size = (image.height, image.width)
    if segmentation_array.shape != expected_size:
        mask_image = Image.fromarray(segmentation_array.astype(np.uint8), mode="L")
        mask_image = mask_image.resize((image.width, image.height), Image.Resampling.NEAREST)
        segmentation_array = np.asarray(mask_image, dtype=np.uint8)

    return (
        HumanParseResult(
            segmentation=segmentation_array.astype(np.int16),
            labels_to_ids=labels_to_ids,
            provider="fashn",
        ),
        None,
    )


@lru_cache(maxsize=1)
def _get_fashn_parser() -> tuple[object, dict[str, int]]:
    try:
        from fashn_human_parser import FashnHumanParser, LABELS_TO_IDS
    except ImportError as exc:
        raise HumanParserError(
            "fashn-human-parser is not installed. Run pip install -r requirements.txt. "
            "The first parser run also downloads model weights from Hugging Face."
        ) from exc

    labels_to_ids = {str(label).lower(): int(label_id) for label, label_id in dict(LABELS_TO_IDS).items()}
    if not labels_to_ids:
        labels_to_ids = DEFAULT_FASHN_LABELS_TO_IDS

    return FashnHumanParser(), labels_to_ids
