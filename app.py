from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, HttpUrl
from typing import Any, Literal, Optional
import numpy as np, cv2, os, time, inspect
import requests
from deepface import DeepFace
from functools import lru_cache
from facecompare_core.service import ImageValidationError, compare_image_bytes

# ---------- Config ----------
os.environ.setdefault("DEEPFACE_HOME", os.path.join(os.getcwd(), "models"))
MODEL_NAME = "ArcFace"
PRIMARY_DETECTOR = "opencv"     # fast
FALLBACK_DETECTOR = "retinaface"  # robust
METRIC = "cosine"
DEFAULT_THRESHOLD = 0.35
MAX_BYTES = 5_000_000
DETECT_SIDE = 640

app = FastAPI(title="Face Verify API (robust)", version="1.3.0")

# ---------- Globals ----------
_MODEL = None
_SUPPORTS_MODEL_ARG = None

def _get_model():
    global _MODEL
    if _MODEL is None:
        _MODEL = DeepFace.build_model(MODEL_NAME)
    return _MODEL

def _detect_model_arg_support():
    """Detect once if DeepFace.represent supports 'model=' kwarg."""
    global _SUPPORTS_MODEL_ARG
    if _SUPPORTS_MODEL_ARG is not None:
        return _SUPPORTS_MODEL_ARG
    try:
        sig = inspect.signature(DeepFace.represent)
        _SUPPORTS_MODEL_ARG = 'model' in sig.parameters
    except Exception:
        _SUPPORTS_MODEL_ARG = False
    return _SUPPORTS_MODEL_ARG

_session = requests.Session()
_session.headers.update({"User-Agent": "face-verify/1.3"})

def _downscale_for_detection(img: np.ndarray, max_side: int = DETECT_SIDE) -> np.ndarray:
    h, w = img.shape[:2]
    m = max(h, w)
    if m <= max_side:
        return img
    s = max_side / float(m)
    return cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)

def _load_image_from_url(url: str) -> np.ndarray:
    try:
        with _session.get(url, timeout=10, stream=True) as r:
            r.raise_for_status()
            content = r.raw.read(MAX_BYTES + 1, decode_content=True)
            if len(content) > MAX_BYTES:
                raise ValueError("Image too large (>5MB)")
            arr = np.frombuffer(content, np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is None:
                raise ValueError("Image decode failed")
            return img
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to fetch image: {e}")

def _cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(1.0 - (np.dot(a, b) / denom))

def _represent_with_detector(img_small: np.ndarray, detector: str, enforce_detection: bool):
    """Call DeepFace.represent using the right signature for your version."""
    if _detect_model_arg_support():
        return DeepFace.represent(
            img_path=img_small,
            model=_get_model(),
            model_name=MODEL_NAME,
            detector_backend=detector,
            enforce_detection=enforce_detection,
            align=True,
            normalization="base",
        )
    else:
        # Older DeepFace - cannot pass a prebuilt model
        return DeepFace.represent(
            img_path=img_small,
            model_name=MODEL_NAME,
            detector_backend=detector,
            enforce_detection=enforce_detection,
            align=True,
            normalization="base",
        )

def _embedding_from_reps(reps):
    if isinstance(reps, dict):
        emb = reps.get("embedding")
    else:
        reps = sorted(reps, key=lambda x: x.get("face_confidence", 0), reverse=True)
        emb = reps[0].get("embedding") if reps else None
    if emb is None:
        raise ValueError("No embedding produced")
    return np.asarray(emb, dtype=np.float32)

@lru_cache(maxsize=256)
def _cached_embedding(url: str, enforce_detection: bool) -> np.ndarray:
    img = _load_image_from_url(url)
    img_small = _downscale_for_detection(img, DETECT_SIDE)

    # Try fast detector first
    try:
        reps = _represent_with_detector(img_small, PRIMARY_DETECTOR, enforce_detection)
        return _embedding_from_reps(reps)
    except ValueError as e:
        # No face or detection failure: try fallback (more robust)
        try:
            reps = _represent_with_detector(img_small, FALLBACK_DETECTOR, enforce_detection)
            return _embedding_from_reps(reps)
        except ValueError:
            # Translate to clean 422 with URL context
            raise HTTPException(
                status_code=422,
                detail=f"No face detected in image: {url}. "
                       f"Try a frontal, well-lit face photo."
            ) from e

# ---------- API ----------
class VerifyRequest(BaseModel):
    url1: HttpUrl
    url2: HttpUrl
    threshold: Optional[float] = None
    enforce_detection: bool = True

class VerifyResponse(BaseModel):
    match: bool
    distance: float
    similarity_percent: float = Field(
        description="Cosine similarity score from 0 to 100; not a probability or accuracy rate."
    )
    threshold: float
    model: str
    detector: str
    elapsed_ms: int


class CompareRequest(BaseModel):
    url1: HttpUrl
    url2: HttpUrl
    recognition_model: Literal["ArcFace"] = "ArcFace"


class CompareResponse(BaseModel):
    status: Literal["success"]
    decision: Literal["MATCH", "NO MATCH", "INCONCLUSIVE"]
    recognition_model: str
    match_percentage: Optional[float] = Field(
        description="Cosine-based display score from 0 to 100; not accuracy or probability."
    )
    similarity_percent: Optional[float] = Field(
        description="Clamped cosine similarity shown as 0-100; not accuracy or probability."
    )
    cosine_similarity: Optional[float]
    cosine_distance: Optional[float]
    euclidean_distance: Optional[float]
    normalized_euclidean_distance: Optional[float]
    threshold: Optional[float]
    image1_quality: dict[str, Any]
    image2_quality: dict[str, Any]
    face_detection: dict[str, Any]
    alignment: dict[str, Any]
    processing_time_ms: int
    warnings: list[str]


def _fetch_image_bytes(url: str) -> bytes:
    try:
        with _session.get(url, timeout=10, stream=True) as response:
            response.raise_for_status()
            content = response.raw.read(MAX_BYTES + 1, decode_content=True)
    except requests.RequestException as exc:
        raise HTTPException(status_code=400, detail=f"Failed to fetch image: {exc}") from exc

    if len(content) > MAX_BYTES:
        raise HTTPException(status_code=400, detail="Image too large (>5MB)")
    return content


@app.post("/compare", response_model=CompareResponse)
def compare_faces(payload: CompareRequest):
    image1 = _fetch_image_bytes(str(payload.url1))
    image2 = _fetch_image_bytes(str(payload.url2))
    try:
        result = compare_image_bytes(
            image1,
            image2,
            model_name=payload.recognition_model,
        )
    except ImageValidationError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return CompareResponse(**result)


@app.post("/verify", response_model=VerifyResponse)
def verify_faces(payload: VerifyRequest):
    t0 = time.time()

    emb1 = _cached_embedding(str(payload.url1), payload.enforce_detection)
    emb2 = _cached_embedding(str(payload.url2), payload.enforce_detection)

    dist = _cosine_distance(emb1, emb2)
    thr = float(payload.threshold if payload.threshold is not None else DEFAULT_THRESHOLD)
    is_match = dist <= thr

    # Inform which detector was actually used last (simple heuristic)
    detector_used = FALLBACK_DETECTOR if PRIMARY_DETECTOR not in _cached_embedding.cache_info().__repr__() else PRIMARY_DETECTOR

    return VerifyResponse(
        match=is_match,
        distance=round(dist, 4),
        similarity_percent=round(max(0.0, min(1.0, 1.0 - dist)) * 100, 2),
        threshold=thr,
        model=MODEL_NAME,
        detector=detector_used,
        elapsed_ms=int((time.time() - t0) * 1000),
    )

@app.on_event("startup")
async def preload_model():
    _ = _get_model()
    _ = _detect_model_arg_support()
    print(f"✅ Model preloaded. represent(model=...) supported? {_}")
