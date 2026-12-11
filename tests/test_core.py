from __future__ import annotations

import io
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient

import app as api_app
from facecompare_core.calibration import calibrate_threshold, evaluate_threshold
from facecompare_core.metrics import compare_embeddings, normalize_embedding
from facecompare_core.preprocessing import (
    MAX_IMAGE_BYTES,
    FaceProcessingError,
    ImageValidationError,
    PreparedFace,
    decode_image,
    prepare_face,
)
from facecompare_core.recognition import generate_embedding
from facecompare_core.service import compare_image_bytes


def _encoded_image(
    image_format: str = "PNG",
    size: tuple[int, int] = (256, 256),
    *,
    orientation: int | None = None,
) -> bytes:
    pixels = np.random.default_rng(42).integers(
        0,
        256,
        size=(size[1], size[0], 3),
        dtype=np.uint8,
    )
    image = Image.fromarray(pixels, mode="RGB")
    output = io.BytesIO()
    options = {}
    if orientation is not None:
        exif = Image.Exif()
        exif[274] = orientation
        options["exif"] = exif
    image.save(output, format=image_format, **options)
    return output.getvalue()


def _fake_face() -> dict:
    return {
        "face": np.zeros((180, 160, 3), dtype=np.uint8),
        "facial_area": {
            "x": 48,
            "y": 30,
            "w": 160,
            "h": 180,
            "left_eye": (105, 92),
            "right_eye": (155, 94),
            "nose": (130, 130),
            "mouth_left": (110, 165),
            "mouth_right": (150, 164),
        },
        "confidence": 0.99,
    }


class ImageValidationTests(unittest.TestCase):
    def test_decodes_supported_formats_to_rgb(self) -> None:
        for image_format in ("JPEG", "PNG", "WEBP"):
            with self.subTest(image_format=image_format):
                decoded = decode_image(_encoded_image(image_format))
                self.assertEqual(decoded.shape, (256, 256, 3))
                self.assertEqual(decoded.dtype, np.uint8)

    def test_corrects_exif_orientation(self) -> None:
        decoded = decode_image(
            _encoded_image("JPEG", size=(80, 128), orientation=6)
        )
        self.assertEqual(decoded.shape, (80, 128, 3))

    def test_rejects_unsupported_and_oversized_images(self) -> None:
        with self.assertRaises(ImageValidationError):
            decode_image(_encoded_image("BMP"))
        with self.assertRaises(ImageValidationError):
            decode_image(b"x" * (MAX_IMAGE_BYTES + 1))


class FaceDetectionAndAlignmentTests(unittest.TestCase):
    def test_extracts_landmarks_and_aligns_one_face(self) -> None:
        with patch(
            "facecompare_core.preprocessing.DeepFace.extract_faces",
            return_value=[_fake_face()],
        ):
            prepared = prepare_face(_encoded_image())
        self.assertEqual(prepared.aligned_bgr.shape, (112, 112, 3))
        self.assertEqual(prepared.face_detection["face_count"], 1)
        self.assertEqual(prepared.alignment["status"], "aligned")
        self.assertTrue(
            {"left_eye", "right_eye", "nose", "mouth_left", "mouth_right"}
            <= set(prepared.alignment["landmarks"])
        )
        self.assertIn("occlusion", prepared.quality)

    def test_reports_no_face_and_multiple_faces(self) -> None:
        image_bytes = _encoded_image()
        with patch("facecompare_core.preprocessing.DeepFace.extract_faces", return_value=[]):
            with self.assertRaises(FaceProcessingError) as no_face:
                prepare_face(image_bytes)
        self.assertEqual(no_face.exception.face_detection["face_count"], 0)

        base_region = _fake_face()
        base_region["confidence"] = 0.0
        with patch(
            "facecompare_core.preprocessing.DeepFace.extract_faces",
            return_value=[base_region],
        ):
            with self.assertRaises(FaceProcessingError) as no_detected_face:
                prepare_face(image_bytes)
        self.assertEqual(no_detected_face.exception.face_detection["face_count"], 0)

        with patch(
            "facecompare_core.preprocessing.DeepFace.extract_faces",
            return_value=[_fake_face(), _fake_face()],
        ):
            with self.assertRaises(FaceProcessingError) as multiple:
                prepare_face(image_bytes)
        self.assertEqual(multiple.exception.face_detection["face_count"], 2)

    def test_marks_severely_blurred_image_unusable(self) -> None:
        uniform = Image.new("RGB", (256, 256), color=(127, 127, 127))
        output = io.BytesIO()
        uniform.save(output, format="PNG")
        with patch(
            "facecompare_core.preprocessing.DeepFace.extract_faces",
            return_value=[_fake_face()],
        ):
            prepared = prepare_face(output.getvalue())
        self.assertFalse(prepared.quality["usable"])
        self.assertIn("Image is severely blurred", prepared.warnings)

    def test_missing_landmarks_include_detection_details(self) -> None:
        face = _fake_face()
        del face["facial_area"]["nose"]
        with patch(
            "facecompare_core.preprocessing.DeepFace.extract_faces",
            return_value=[face],
        ):
            with self.assertRaises(FaceProcessingError) as error:
                prepare_face(_encoded_image())
        self.assertEqual(error.exception.face_detection["face_count"], 1)


class EmbeddingMetricTests(unittest.TestCase):
    def test_normalizes_and_calculates_expected_distances(self) -> None:
        vector = normalize_embedding(np.array([3.0, 4.0]))
        np.testing.assert_allclose(vector, [0.6, 0.8])
        result = compare_embeddings(np.array([1.0, 0.0]), np.array([0.0, 1.0]))
        self.assertAlmostEqual(result["cosine_similarity"], 0.0)
        self.assertAlmostEqual(result["cosine_distance"], 1.0)
        self.assertAlmostEqual(result["euclidean_distance"], np.sqrt(2.0))
        self.assertAlmostEqual(result["normalized_euclidean_distance"], np.sqrt(2.0))

    def test_rejects_zero_norm_nonfinite_and_mismatched_embeddings(self) -> None:
        with self.assertRaises(ValueError):
            normalize_embedding(np.zeros(3))
        with self.assertRaises(ValueError):
            normalize_embedding(np.array([np.nan, 1.0]))
        with self.assertRaises(ValueError):
            compare_embeddings(np.ones(2), np.ones(3))

    def test_normalized_euclidean_matches_cosine_identity(self) -> None:
        result = compare_embeddings(np.array([1.0, 0.0]), np.array([0.8, 0.6]))
        self.assertAlmostEqual(
            result["normalized_euclidean_distance"],
            np.sqrt(2.0 * result["cosine_distance"]),
        )


class CalibrationTests(unittest.TestCase):
    def test_calibrates_and_evaluates_on_explicit_threshold(self) -> None:
        labels = [1, 1, 0, 0]
        distances = [0.1, 0.2, 0.8, 0.9]
        result = calibrate_threshold(
            labels,
            distances,
            criterion="max_far",
            max_far=0.0,
        )
        self.assertAlmostEqual(result["auc"], 1.0)
        evaluation = evaluate_threshold(labels, distances, result["threshold"])
        self.assertEqual(evaluation["far"], 0.0)
        self.assertEqual(evaluation["frr"], 0.0)
        self.assertEqual(evaluation["f1"], 1.0)

    def test_requires_both_pair_classes_and_valid_far(self) -> None:
        with self.assertRaises(ValueError):
            calibrate_threshold([1, 1], [0.1, 0.2], criterion="eer")
        with self.assertRaises(ValueError):
            calibrate_threshold(
                [1, 0],
                [0.1, 0.8],
                criterion="max_far",
                max_far=1.1,
            )


class RecognitionAndDecisionTests(unittest.TestCase):
    def test_deepface_embedding_is_l2_normalized(self) -> None:
        image = np.zeros((112, 112, 3), dtype=np.uint8)
        with (
            patch("facecompare_core.recognition._load_deepface_model"),
            patch(
                "facecompare_core.recognition.DeepFace.represent",
                return_value=[{"embedding": [3.0, 4.0]}],
            ),
        ):
            embedding = generate_embedding(image, "ArcFace")
        np.testing.assert_allclose(embedding, [0.6, 0.8])

    def test_unavailable_calibration_returns_inconclusive_with_real_scores(self) -> None:
        image_bytes = b"synthetic"
        prepared = PreparedFace(
            aligned_bgr=np.zeros((112, 112, 3), dtype=np.uint8),
            face_detection={"detector": "retinaface", "face_count": 1},
            alignment={"status": "aligned"},
            quality={"usable": True, "quality_score": 0.9},
            warnings=(),
        )
        with (
            patch("facecompare_core.service.prepare_face", return_value=prepared),
            patch(
                "facecompare_core.service.generate_embedding",
                side_effect=[np.array([1.0, 0.0]), np.array([0.8, 0.6])],
            ),
            patch("facecompare_core.service.load_calibrated_threshold", return_value=None),
        ):
            result = compare_image_bytes(image_bytes, image_bytes)
        self.assertEqual(result["decision"], "INCONCLUSIVE")
        self.assertAlmostEqual(result["cosine_similarity"], 0.8)
        self.assertEqual(result["match_percentage"], 80.0)
        self.assertEqual(result["similarity_percent"], 80.0)
        self.assertIsNone(result["threshold"])
        self.assertTrue(any("No validated threshold" in item for item in result["warnings"]))

    def test_both_images_receive_detection_diagnostics_on_failure(self) -> None:
        failure = FaceProcessingError(
            "No face detected",
            face_detection={"detector": "retinaface", "face_count": 0},
        )
        with patch(
            "facecompare_core.service.prepare_face",
            side_effect=[failure, failure],
        ):
            result = compare_image_bytes(b"first", b"second")
        self.assertEqual(result["decision"], "INCONCLUSIVE")
        self.assertEqual(result["face_detection"]["image1"]["face_count"], 0)
        self.assertEqual(result["face_detection"]["image2"]["face_count"], 0)

    def test_compare_api_response_schema_and_legacy_route(self) -> None:
        result = {
            "status": "success",
            "decision": "INCONCLUSIVE",
            "recognition_model": "ArcFace",
            "match_percentage": 80.0,
            "similarity_percent": 80.0,
            "cosine_similarity": 0.8,
            "cosine_distance": 0.2,
            "euclidean_distance": 0.6324555,
            "normalized_euclidean_distance": 0.6324555,
            "threshold": None,
            "image1_quality": {"quality_score": 0.9},
            "image2_quality": {"quality_score": 0.9},
            "face_detection": {},
            "alignment": {},
            "processing_time_ms": 1,
            "warnings": ["No validated threshold"],
        }
        client = TestClient(api_app.app)
        with (
            patch("app._fetch_image_bytes", return_value=b"synthetic"),
            patch("app.compare_image_bytes", return_value=result),
        ):
            response = client.post(
                "/compare",
                json={
                    "url1": "https://example.test/one.jpg",
                    "url2": "https://example.test/two.webp",
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["decision"], "INCONCLUSIVE")
        self.assertIsNone(response.json()["threshold"])
        self.assertIn("/verify", {route.path for route in api_app.app.routes})


if __name__ == "__main__":
    unittest.main()
