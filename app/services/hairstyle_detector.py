from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError

from app.services.human_parser import parse_human


class HairstyleDetectionError(RuntimeError):
    """Raised when hairstyle detection cannot run."""


@dataclass(frozen=True)
class HairstyleDetectionResult:
    style: str
    confidence: float
    debug: dict[str, str]


def detect_hairstyle(image_bytes: bytes) -> HairstyleDetectionResult:
    try:
        image = Image.open(BytesIO(image_bytes)).convert("RGBA")
    except (UnidentifiedImageError, OSError) as exc:
        raise HairstyleDetectionError("Input image could not be opened for hairstyle detection") from exc

    parser_image = image.copy()
    parser_image.thumbnail((768, 768), Image.Resampling.LANCZOS)
    parsed_human, parser_error = parse_human(parser_image)
    if parsed_human is None:
        raise HairstyleDetectionError(f"Human parser hairstyle detection failed: {parser_error or 'unknown failure'}")

    labels_to_ids = parsed_human.labels_to_ids
    segmentation = parsed_human.segmentation
    hair_id = labels_to_ids.get("hair")
    face_id = labels_to_ids.get("face")
    background_id = labels_to_ids.get("background", 0)

    person_mask = segmentation != background_id
    person_pixels = int(person_mask.sum())
    if person_pixels < 20:
        raise HairstyleDetectionError("Input image does not contain enough visible person pixels")

    hair_mask = segmentation == hair_id if hair_id is not None else np.zeros(segmentation.shape, dtype=bool)
    face_mask = segmentation == face_id if face_id is not None else np.zeros(segmentation.shape, dtype=bool)
    hair_pixels = int(hair_mask.sum())
    face_pixels = int(face_mask.sum())

    min_hair_pixels = max(12, int(person_pixels * 0.004), int(face_pixels * 0.08))
    if hair_pixels < min_hair_pixels:
        return HairstyleDetectionResult(
            style="bald",
            confidence=0.86,
            debug={
                "hair_pixels": str(hair_pixels),
                "face_pixels": str(face_pixels),
                "person_pixels": str(person_pixels),
                "min_hair_pixels": str(min_hair_pixels),
                "reason": "hair mask below bald threshold",
            },
        )

    hair_box = _mask_bbox(hair_mask)
    face_box = _mask_bbox(face_mask) if face_pixels else _mask_bbox(person_mask)
    face_height = max(1, face_box[3] - face_box[1] + 1)
    hair_height = max(1, hair_box[3] - hair_box[1] + 1)
    hair_width = max(1, hair_box[2] - hair_box[0] + 1)
    hair_to_face_ratio = hair_pixels / max(1, face_pixels)
    height_ratio = hair_height / face_height
    density = hair_pixels / max(1, hair_width * hair_height)
    face_width = max(1, face_box[2] - face_box[0] + 1)
    face_center_x = (face_box[0] + face_box[2]) / 2

    y_indices, x_indices = np.where(hair_mask)
    left_pixels = int((x_indices < face_center_x).sum())
    right_pixels = int((x_indices >= face_center_x).sum())
    side_imbalance = abs(left_pixels - right_pixels) / max(1, hair_pixels)
    lower_cutoff = face_box[1] + int(face_height * 0.66)
    below_face_cutoff = face_box[3] - int(face_height * 0.08)
    lower_hair_pixels = int((y_indices >= lower_cutoff).sum())
    below_face_pixels = int((y_indices >= below_face_cutoff).sum())
    lower_hair_ratio = lower_hair_pixels / max(1, hair_pixels)
    below_face_ratio = below_face_pixels / max(1, hair_pixels)
    side_region = (
        ((x_indices < face_box[0] - int(face_width * 0.08)) | (x_indices > face_box[2] + int(face_width * 0.08)))
        & (y_indices >= face_box[1] + int(face_height * 0.28))
    )
    side_hair_ratio = int(side_region.sum()) / max(1, hair_pixels)
    side_lower_left = int(
        (
            (x_indices < face_center_x)
            & (y_indices >= face_box[1] + int(face_height * 0.42))
            & ((x_indices < face_box[0]) | (x_indices > face_box[2]))
        ).sum()
    )
    side_lower_right = int(
        (
            (x_indices >= face_center_x)
            & (y_indices >= face_box[1] + int(face_height * 0.42))
            & ((x_indices < face_box[0]) | (x_indices > face_box[2]))
        ).sum()
    )
    lower_side_pixels = side_lower_left + side_lower_right
    lower_side_imbalance = (
        abs(side_lower_left - side_lower_right) / max(1, lower_side_pixels)
        if lower_side_pixels
        else 0.0
    )
    top_extension_ratio = max(0, face_box[1] - hair_box[1]) / face_height
    hair_bottom_face_delta = (hair_box[3] - face_box[3]) / face_height

    central_hair = hair_mask[
        max(0, face_box[1]) : min(hair_mask.shape[0], face_box[1] + int(face_height * 0.45)),
        max(0, face_box[0] + int((face_box[2] - face_box[0]) * 0.22)) : min(
            hair_mask.shape[1],
            face_box[2] - int((face_box[2] - face_box[0]) * 0.22),
        ),
    ]
    bang_score = int(central_hair.sum()) / max(1, hair_pixels)
    forehead_hair = hair_mask[
        max(0, face_box[1]) : min(hair_mask.shape[0], face_box[1] + int(face_height * 0.32)),
        max(0, face_box[0] + int(face_width * 0.15)) : min(hair_mask.shape[1], face_box[2] - int(face_width * 0.15)),
    ]
    forehead_score = int(forehead_hair.sum()) / max(1, hair_pixels)

    debug = {
        "hair_pixels": str(hair_pixels),
        "face_pixels": str(face_pixels),
        "person_pixels": str(person_pixels),
        "hair_face_ratio": f"{hair_to_face_ratio:.4f}",
        "hair_height_face_ratio": f"{height_ratio:.4f}",
        "hair_density": f"{density:.4f}",
        "side_imbalance": f"{side_imbalance:.4f}",
        "bang_score": f"{bang_score:.4f}",
        "forehead_score": f"{forehead_score:.4f}",
        "lower_hair_ratio": f"{lower_hair_ratio:.4f}",
        "below_face_ratio": f"{below_face_ratio:.4f}",
        "side_hair_ratio": f"{side_hair_ratio:.4f}",
        "lower_side_imbalance": f"{lower_side_imbalance:.4f}",
        "top_extension_ratio": f"{top_extension_ratio:.4f}",
        "hair_bottom_face_delta": f"{hair_bottom_face_delta:.4f}",
        "hair_box": ",".join(str(value) for value in hair_box),
        "face_box": ",".join(str(value) for value in face_box),
    }

    if below_face_ratio >= 0.13 and side_hair_ratio >= 0.14:
        if lower_side_imbalance >= 0.42 and lower_side_pixels >= max(10, int(hair_pixels * 0.08)):
            return HairstyleDetectionResult("ponytail", 0.68 + min(0.22, lower_side_imbalance * 0.28), debug)
        if below_face_ratio >= 0.22 or hair_bottom_face_delta >= 0.18:
            return HairstyleDetectionResult("long", 0.7 + min(0.22, below_face_ratio * 0.5), debug)
        return HairstyleDetectionResult("bob", 0.66 + min(0.2, side_hair_ratio * 0.45), debug)

    if side_imbalance >= 0.28 and bang_score < 0.16:
        return HairstyleDetectionResult("side_part", 0.68 + min(0.24, side_imbalance * 0.4), debug)

    if bang_score >= 0.18 or forehead_score >= 0.14:
        return HairstyleDetectionResult("bangs", 0.66 + min(0.24, max(bang_score, forehead_score)), debug)

    if top_extension_ratio >= 0.46 or height_ratio >= 0.78 or density <= 0.4:
        return HairstyleDetectionResult("messy", 0.64 + min(0.22, abs(height_ratio - 0.72) * 0.4), debug)

    return HairstyleDetectionResult("short", 0.72, debug)


def _mask_bbox(mask: np.ndarray) -> tuple[int, int, int, int]:
    y_indices, x_indices = np.where(mask)
    if len(x_indices) == 0 or len(y_indices) == 0:
        return (0, 0, mask.shape[1] - 1, mask.shape[0] - 1)
    return int(x_indices.min()), int(y_indices.min()), int(x_indices.max()), int(y_indices.max())
