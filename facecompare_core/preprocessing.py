from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO
from typing import Any

import cv2
import numpy as np
from deepface import DeepFace
from PIL import Image, ImageOps, UnidentifiedImageError


MAX_IMAGE_BYTES = 5_000_000
MAX_IMAGE_PIXELS = 20_000_000
MIN_IMAGE_SIDE = 64
MIN_FACE_SIDE = 64
ALIGNED_SIZE = 112
MIN_BLUR_VARIANCE = 20.0
MIN_CONTRAST = 15.0
MIN_BRIGHTNESS = 35.0
MAX_BRIGHTNESS = 225.0
MAX_EXPOSURE_FRACTION = 0.20
MAX_POSE_DEGREES = 40.0
MAX_ALIGNMENT_ERROR = 12.0

_SUPPORTED_FORMATS = {"JPEG", "PNG", "WEBP"}
_ARC_FACE_TEMPLATE = np.asarray(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


class ImageValidationError(ValueError):
    pass


class FaceProcessingError(ValueError):
    def __init__(
        self,
        message: str,
        *,
        face_detection: dict[str, Any] | None = None,
        alignment: dict[str, Any] | None = None,
        quality: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.face_detection = face_detection or {}
        self.alignment = alignment or {}
        self.quality = quality or {}


@dataclass(frozen=True)
class PreparedFace:
    aligned_bgr: np.ndarray
    face_detection: dict[str, Any]
    alignment: dict[str, Any]
    quality: dict[str, Any]
    warnings: tuple[str, ...]


def decode_image(image_bytes: bytes) -> np.ndarray:
    if not image_bytes:
        raise ImageValidationError("Image is empty")
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise ImageValidationError(f"Image exceeds the {MAX_IMAGE_BYTES}-byte limit")

    try:
        with Image.open(BytesIO(image_bytes)) as image:
            if image.format not in _SUPPORTED_FORMATS:
                raise ImageValidationError("Supported image formats are JPG, PNG, and WebP")
            if getattr(image, "n_frames", 1) != 1:
                raise ImageValidationError("Animated images are not supported")
            width, height = image.size
            if width < MIN_IMAGE_SIDE or height < MIN_IMAGE_SIDE:
                raise ImageValidationError("Image dimensions must be at least 64 by 64 pixels")
            if width * height > MAX_IMAGE_PIXELS:
                raise ImageValidationError("Image dimensions exceed the pixel limit")
            image.load()
            oriented = ImageOps.exif_transpose(image).convert("RGB")
            return np.asarray(oriented, dtype=np.uint8)
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageValidationError("Image could not be decoded") from exc


def _image_quality(rgb: np.ndarray) -> dict[str, float | int]:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    brightness = float(np.mean(gray))
    contrast = float(np.std(gray))
    blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    return {
        "width": int(rgb.shape[1]),
        "height": int(rgb.shape[0]),
        "brightness": round(brightness, 2),
        "contrast": round(contrast, 2),
        "blur_variance": round(blur_variance, 2),
        "underexposed_fraction": round(float(np.mean(gray <= 5)), 4),
        "overexposed_fraction": round(float(np.mean(gray >= 250)), 4),
    }


def _five_landmarks(facial_area: dict[str, Any]) -> np.ndarray:
    required = ("left_eye", "right_eye", "nose", "mouth_left", "mouth_right")
    points = [facial_area.get(name) for name in required]
    if any(
        not isinstance(point, (list, tuple, np.ndarray)) or len(point) != 2
        for point in points
    ):
        raise FaceProcessingError("RetinaFace did not return all five facial landmarks")

    eyes = sorted((points[0], points[1]), key=lambda point: point[0])
    mouth = sorted((points[3], points[4]), key=lambda point: point[0])
    ordered = [eyes[0], eyes[1], points[2], mouth[0], mouth[1]]
    return np.asarray(ordered, dtype=np.float32)


def _estimate_pose(landmarks: np.ndarray, image_shape: tuple[int, ...]) -> dict[str, float]:
    width = image_shape[1]
    height = image_shape[0]
    model_points = np.asarray(
        [
            [-30.0, -30.0, 30.0],
            [30.0, -30.0, 30.0],
            [0.0, 0.0, 0.0],
            [-25.0, 30.0, 25.0],
            [25.0, 30.0, 25.0],
        ],
        dtype=np.float64,
    )
    image_points = landmarks.astype(np.float64)
    focal_length = float(max(width, height))
    camera_matrix = np.asarray(
        [
            [focal_length, 0.0, width / 2.0],
            [0.0, focal_length, height / 2.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    success, rotation_vector, _ = cv2.solvePnP(
        model_points,
        image_points,
        camera_matrix,
        np.zeros((4, 1), dtype=np.float64),
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not success:
        raise FaceProcessingError("Head pose could not be estimated")

    rotation, _ = cv2.Rodrigues(rotation_vector)
    sy = float(np.sqrt(rotation[0, 0] ** 2 + rotation[1, 0] ** 2))
    if sy < 1e-6:
        pitch = np.arctan2(-rotation[1, 2], rotation[1, 1])
        yaw = np.arctan2(-rotation[2, 0], sy)
        roll = 0.0
    else:
        pitch = np.arctan2(rotation[2, 1], rotation[2, 2])
        yaw = np.arctan2(-rotation[2, 0], sy)
        roll = np.arctan2(rotation[1, 0], rotation[0, 0])
    return {
        "pitch_degrees": float(np.degrees(pitch)),
        "yaw_degrees": float(np.degrees(yaw)),
        "roll_degrees": float(np.degrees(roll)),
        "method": "five-point solvePnP approximation",
    }


def prepare_face(image_bytes: bytes) -> PreparedFace:
    rgb = decode_image(image_bytes)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    quality: dict[str, Any] = _image_quality(rgb)

    try:
        faces = DeepFace.extract_faces(
            img_path=bgr,
            detector_backend="retinaface",
            enforce_detection=False,
            align=False,
            color_face="bgr",
            normalize_face=False,
        )
    except (ValueError, cv2.error) as exc:
        raise FaceProcessingError("RetinaFace detection failed", quality=quality) from exc

    if not faces:
        raise FaceProcessingError(
            "No face detected",
            face_detection={"detector": "retinaface", "face_count": 0},
            quality=quality,
        )
    if len(faces) != 1:
        raise FaceProcessingError(
            "Expected exactly one face in each image",
            face_detection={"detector": "retinaface", "face_count": len(faces)},
            quality=quality,
        )

    face = faces[0]
    if float(face.get("confidence", 0.0)) <= 0.0:
        raise FaceProcessingError(
            "No face detected",
            face_detection={"detector": "retinaface", "face_count": 0},
            quality=quality,
        )
    facial_area = face["facial_area"]
    face_width = int(facial_area["w"])
    face_height = int(facial_area["h"])
    detection = {
        "detector": "retinaface",
        "face_count": 1,
        "confidence": float(face["confidence"]),
        "bounding_box": {
            "x": int(facial_area["x"]),
            "y": int(facial_area["y"]),
            "width": face_width,
            "height": face_height,
        },
    }
    if min(face_width, face_height) < MIN_FACE_SIDE:
        raise FaceProcessingError(
            "Detected face is too small for reliable comparison",
            face_detection=detection,
            quality=quality,
        )

    try:
        landmarks = _five_landmarks(facial_area)
    except FaceProcessingError as exc:
        raise FaceProcessingError(
            str(exc),
            face_detection=detection,
            quality=quality,
        ) from exc
    try:
        matrix, _ = cv2.estimateAffinePartial2D(
            landmarks,
            _ARC_FACE_TEMPLATE,
            method=cv2.LMEDS,
        )
    except cv2.error as exc:
        raise FaceProcessingError(
            "Five-point face alignment failed",
            face_detection=detection,
            alignment={"status": "failed"},
            quality=quality,
        ) from exc
    if matrix is None:
        raise FaceProcessingError(
            "Five-point face alignment failed",
            face_detection=detection,
            alignment={"status": "failed"},
            quality=quality,
        )
    projected = cv2.transform(landmarks[None, :, :], matrix)[0]
    alignment_error = float(np.sqrt(np.mean(np.sum((projected - _ARC_FACE_TEMPLATE) ** 2, axis=1))))
    aligned = cv2.warpAffine(
        bgr,
        matrix,
        (ALIGNED_SIZE, ALIGNED_SIZE),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    try:
        pose = _estimate_pose(landmarks, bgr.shape)
    except (cv2.error, FaceProcessingError) as exc:
        raise FaceProcessingError(
            "Head pose could not be estimated",
            face_detection=detection,
            alignment={"status": "aligned", "reprojection_error_pixels": alignment_error},
            quality=quality,
        ) from exc
    alignment = {
        "status": "aligned",
        "landmarks": {
            "eye_image_left": landmarks[0].tolist(),
            "eye_image_right": landmarks[1].tolist(),
            "left_eye": list(facial_area["left_eye"]),
            "right_eye": list(facial_area["right_eye"]),
            "nose": landmarks[2].tolist(),
            "mouth_image_left": landmarks[3].tolist(),
            "mouth_image_right": landmarks[4].tolist(),
            "mouth_left": list(facial_area["mouth_left"]),
            "mouth_right": list(facial_area["mouth_right"]),
        },
        "output_size": [ALIGNED_SIZE, ALIGNED_SIZE],
        "reprojection_error_pixels": alignment_error,
    }
    quality["face_width"] = face_width
    quality["face_height"] = face_height
    quality["pose"] = pose
    quality["occlusion"] = {
        "assessment": "not_available",
        "detected": None,
    }

    brightness = float(quality["brightness"])
    blur = float(quality["blur_variance"])
    contrast = float(quality["contrast"])
    underexposed = float(quality["underexposed_fraction"])
    overexposed = float(quality["overexposed_fraction"])
    max_pose = max(abs(pose["yaw_degrees"]), abs(pose["pitch_degrees"]))
    lighting_score = min(
        max(0.0, 1.0 - abs(brightness - 127.5) / 127.5),
        max(0.0, 1.0 - max(underexposed, overexposed) / MAX_EXPOSURE_FRACTION),
    )
    quality_score = float(
        np.mean(
            [
                min(max(float(face["confidence"]), 0.0), 1.0),
                min(blur / 100.0, 1.0),
                min(face_width * face_height / (4.0 * ALIGNED_SIZE**2), 1.0),
                lighting_score,
                min(contrast / 50.0, 1.0),
                max(0.0, 1.0 - max_pose / 60.0),
                max(0.0, 1.0 - alignment_error / 24.0),
            ]
        )
    )
    quality["quality_score"] = round(quality_score, 3)

    warnings: list[str] = [
        "Facial occlusion is not automatically assessed by this pipeline."
    ]
    if blur < MIN_BLUR_VARIANCE:
        warnings.append("Image is severely blurred")
    if contrast < MIN_CONTRAST:
        warnings.append("Image contrast is too low")
    if brightness < MIN_BRIGHTNESS:
        warnings.append("Image is underexposed")
    if brightness > MAX_BRIGHTNESS:
        warnings.append("Image is overexposed")
    if underexposed > MAX_EXPOSURE_FRACTION:
        warnings.append("Image contains excessive underexposed areas")
    if overexposed > MAX_EXPOSURE_FRACTION:
        warnings.append("Image contains excessive overexposed areas")
    if max_pose > MAX_POSE_DEGREES:
        warnings.append("Head pose exceeds the supported rotation range")
    if alignment_error > MAX_ALIGNMENT_ERROR:
        warnings.append("Face alignment error is too high")
    if quality_score < 0.45:
        warnings.append("Overall image quality is insufficient")
    quality["usable"] = not any(
        warning in warnings
        for warning in (
            "Image is severely blurred",
            "Image contrast is too low",
            "Image is underexposed",
            "Image is overexposed",
            "Image contains excessive underexposed areas",
            "Image contains excessive overexposed areas",
            "Head pose exceeds the supported rotation range",
            "Face alignment error is too high",
            "Overall image quality is insufficient",
        )
    )

    return PreparedFace(
        aligned_bgr=aligned,
        face_detection=detection,
        alignment=alignment,
        quality=quality,
        warnings=tuple(warnings),
    )
