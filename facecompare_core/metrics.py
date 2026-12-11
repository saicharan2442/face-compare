from __future__ import annotations

import numpy as np


def normalize_embedding(embedding: np.ndarray) -> np.ndarray:
    vector = np.asarray(embedding, dtype=np.float64)
    if vector.ndim != 1 or vector.size == 0:
        raise ValueError("An embedding must be a non-empty one-dimensional vector")
    if not np.all(np.isfinite(vector)):
        raise ValueError("An embedding must contain only finite values")

    norm = float(np.linalg.norm(vector))
    if norm <= np.finfo(np.float64).eps:
        raise ValueError("A zero-norm embedding cannot be compared")
    return vector / norm


def compare_embeddings(first: np.ndarray, second: np.ndarray) -> dict[str, float]:
    first_normalized = normalize_embedding(first)
    second_normalized = normalize_embedding(second)
    if first_normalized.shape != second_normalized.shape:
        raise ValueError("Embeddings from different dimensions or models cannot be compared")

    cosine_similarity = float(np.clip(np.dot(first_normalized, second_normalized), -1.0, 1.0))
    cosine_distance = 1.0 - cosine_similarity
    euclidean_distance = float(np.linalg.norm(first_normalized - second_normalized))
    normalized_euclidean_distance = float(
        np.sqrt(max(0.0, 2.0 * (1.0 - cosine_similarity)))
    )
    return {
        "cosine_similarity": cosine_similarity,
        "cosine_distance": cosine_distance,
        "euclidean_distance": euclidean_distance,
        "normalized_euclidean_distance": normalized_euclidean_distance,
    }
