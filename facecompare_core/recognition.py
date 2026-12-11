from __future__ import annotations

from functools import lru_cache
from importlib.metadata import version
from threading import RLock
from typing import Any

import numpy as np
from deepface import DeepFace

from .metrics import normalize_embedding


SUPPORTED_MODELS = ("ArcFace",)
_MODEL_LOCK = RLock()


def recognition_model_version(model_name: str) -> str:
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported recognition model: {model_name}")
    return version("deepface")


@lru_cache(maxsize=len(SUPPORTED_MODELS))
def _load_deepface_model(model_name: str) -> Any:
    return DeepFace.build_model(model_name)


def load_recognition_model(model_name: str) -> None:
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported recognition model: {model_name}")
    with _MODEL_LOCK:
        _load_deepface_model(model_name)


def generate_embedding(aligned_bgr: np.ndarray, model_name: str = "ArcFace") -> np.ndarray:
    if model_name not in SUPPORTED_MODELS:
        raise ValueError(f"Unsupported recognition model: {model_name}")

    load_recognition_model(model_name)
    with _MODEL_LOCK:
        representations = DeepFace.represent(
            img_path=aligned_bgr,
            model_name=model_name,
            detector_backend="skip",
            enforce_detection=False,
            align=False,
            normalization="base",
            l2_normalize=False,
        )
        if not representations:
            raise ValueError(f"{model_name} did not produce an embedding")
        embedding = representations[0]["embedding"]

    return normalize_embedding(np.asarray(embedding, dtype=np.float64))
