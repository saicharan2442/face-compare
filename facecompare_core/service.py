from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from . import PREPROCESSING_VERSION
from .metrics import compare_embeddings
from .preprocessing import FaceProcessingError, ImageValidationError, PreparedFace, prepare_face
from .recognition import generate_embedding, recognition_model_version

_CALIBRATION_DIR = Path(__file__).resolve().parent.parent / "calibrations"


def load_calibrated_threshold(model_name: str) -> float | None:
    calibration_path = _CALIBRATION_DIR / f"{model_name}.json"
    try:
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Unable to read calibration file: {calibration_path}") from exc

    if calibration.get("model") != model_name:
        raise ValueError(f"Calibration model does not match {model_name}")
    if calibration.get("preprocessing_version") != PREPROCESSING_VERSION:
        raise ValueError("Calibration was created with a different preprocessing version")
    if calibration.get("model_version") != recognition_model_version(model_name):
        raise ValueError("Calibration was created with a different recognition-model version")
    threshold = calibration.get("threshold")
    if not isinstance(threshold, (int, float)) or not -1e-12 <= float(threshold) <= 2.0:
        raise ValueError("Calibration file contains an invalid cosine-distance threshold")
    return float(threshold)


def compare_image_bytes(
    image1_bytes: bytes,
    image2_bytes: bytes,
    *,
    model_name: str = "ArcFace",
) -> dict[str, Any]:
    started = time.perf_counter()
    prepared: list[PreparedFace | None] = [None, None]
    errors: list[str] = []
    warnings: list[str] = []
    image_qualities: list[dict[str, Any]] = [{}, {}]
    detections: list[dict[str, Any]] = [{}, {}]
    alignments: list[dict[str, Any]] = [{}, {}]

    for index, image_bytes in enumerate((image1_bytes, image2_bytes)):
        try:
            prepared[index] = prepare_face(image_bytes)
            image_qualities[index] = prepared[index].quality
            detections[index] = prepared[index].face_detection
            alignments[index] = prepared[index].alignment
            warnings.extend(
                f"image{index + 1}: {warning}" for warning in prepared[index].warnings
            )
        except FaceProcessingError as exc:
            errors.append(f"image{index + 1}: {exc}")
            image_qualities[index] = exc.quality
            detections[index] = exc.face_detection
            alignments[index] = exc.alignment

    if errors:
        return {
            "status": "success",
            "decision": "INCONCLUSIVE",
            "recognition_model": model_name,
            "match_percentage": None,
            "similarity_percent": None,
            "cosine_similarity": None,
            "cosine_distance": None,
            "euclidean_distance": None,
            "normalized_euclidean_distance": None,
            "threshold": None,
            "image1_quality": image_qualities[0],
            "image2_quality": image_qualities[1],
            "face_detection": {"image1": detections[0], "image2": detections[1]},
            "alignment": {"image1": alignments[0], "image2": alignments[1]},
            "processing_time_ms": int((time.perf_counter() - started) * 1000),
            "warnings": errors + warnings,
        }

    first, second = prepared
    if first is None or second is None:
        raise RuntimeError("Both images must be prepared before comparison")

    threshold = load_calibrated_threshold(model_name)
    if not first.quality["usable"] or not second.quality["usable"]:
        warnings.append("Comparison skipped because at least one image failed quality checks")
        decision = "INCONCLUSIVE"
        scores = {
            "cosine_similarity": None,
            "cosine_distance": None,
            "euclidean_distance": None,
            "normalized_euclidean_distance": None,
        }
    else:
        try:
            first_embedding = generate_embedding(first.aligned_bgr, model_name)
            second_embedding = generate_embedding(second.aligned_bgr, model_name)
            scores = compare_embeddings(first_embedding, second_embedding)
        except ValueError as exc:
            warnings.append(f"Embedding comparison unavailable: {exc}")
            scores = {
                "cosine_similarity": None,
                "cosine_distance": None,
                "euclidean_distance": None,
                "normalized_euclidean_distance": None,
            }

        if scores["cosine_distance"] is None:
            decision = "INCONCLUSIVE"
        elif threshold is None:
            warnings.append(
                f"No validated threshold is installed for {model_name}; "
                "calibrate it with independent labeled data"
            )
            decision = "INCONCLUSIVE"
        else:
            decision = "MATCH" if scores["cosine_distance"] <= threshold else "NO MATCH"

    if threshold is None and not any("No validated threshold" in warning for warning in warnings):
        warnings.append(
            f"No validated threshold is installed for {model_name}; "
            "calibrate it with independent labeled data"
        )

    cosine_similarity = scores["cosine_similarity"]
    similarity_percent = (
        round(max(0.0, min(1.0, float(cosine_similarity))) * 100.0, 2)
        if cosine_similarity is not None
        else None
    )
    return {
        "status": "success",
        "decision": decision,
        "recognition_model": model_name,
        "match_percentage": similarity_percent,
        "similarity_percent": similarity_percent,
        **scores,
        "threshold": threshold,
        "image1_quality": image_qualities[0],
        "image2_quality": image_qualities[1],
        "face_detection": {
            "image1": detections[0],
            "image2": detections[1],
        },
        "alignment": {"image1": alignments[0], "image2": alignments[1]},
        "processing_time_ms": int((time.perf_counter() - started) * 1000),
        "warnings": warnings,
    }


__all__ = ["ImageValidationError", "compare_image_bytes"]
