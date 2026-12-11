from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import cv2
import numpy as np
from sklearn.metrics import auc, roc_curve
from deepface import DeepFace

from facecompare_core import PREPROCESSING_VERSION
from facecompare_core.calibration import (
    CalibrationCriterion,
    calibrate_threshold,
    evaluate_threshold,
)
from facecompare_core.metrics import compare_embeddings
from facecompare_core.preprocessing import (
    MAX_BRIGHTNESS,
    MAX_EXPOSURE_FRACTION,
    MAX_POSE_DEGREES,
    MAX_ALIGNMENT_ERROR,
    MIN_BLUR_VARIANCE,
    MIN_BRIGHTNESS,
    MIN_CONTRAST,
    MIN_FACE_SIDE,
    PreparedFace,
    prepare_face,
)
from facecompare_core.recognition import (
    SUPPORTED_MODELS,
    generate_embedding,
    load_recognition_model,
    recognition_model_version,
)

BENCHMARK_MODELS = (*SUPPORTED_MODELS, "LegacyArcFace")
_REQUIRED_COLUMNS = {
    "image1",
    "image2",
    "label",
    "person1_id",
    "person2_id",
}


@lru_cache(maxsize=512)
def _prepare_local_image(image_path: str) -> PreparedFace:
    return prepare_face(Path(image_path).read_bytes())


def _read_manifest(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames is None or not _REQUIRED_COLUMNS.issubset(reader.fieldnames):
            missing = sorted(_REQUIRED_COLUMNS.difference(reader.fieldnames or ()))
            raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
        rows: list[dict[str, Any]] = []
        for line_number, row in enumerate(reader, start=2):
            label_text = (row["label"] or "").strip().lower()
            if label_text not in {"genuine", "impostor"}:
                raise ValueError(
                    f"{path}:{line_number}: label must be 'genuine' or 'impostor'"
                )
            person1 = (row["person1_id"] or "").strip()
            person2 = (row["person2_id"] or "").strip()
            if not person1 or not person2:
                raise ValueError(f"{path}:{line_number}: person IDs are required")
            label = int(label_text == "genuine")
            if (label == 1) != (person1 == person2):
                raise ValueError(
                    f"{path}:{line_number}: label conflicts with the supplied person IDs"
                )
            first_path = (path.parent / row["image1"]).resolve()
            second_path = (path.parent / row["image2"]).resolve()
            if not first_path.is_file() or not second_path.is_file():
                raise ValueError(f"{path}:{line_number}: an image path does not exist")
            rows.append(
                {
                    "image1": str(first_path),
                    "image2": str(second_path),
                    "label": label,
                    "person1_id": person1,
                    "person2_id": person2,
                    "line_number": line_number,
                }
            )
    if not rows or len({row["label"] for row in rows}) != 2:
        raise ValueError(f"{path} must contain both genuine and impostor pairs")
    return rows


def _validate_disjoint_people(
    training: list[dict[str, Any]],
    testing: list[dict[str, Any]],
) -> None:
    training_people = {
        person for row in training for person in (row["person1_id"], row["person2_id"])
    }
    testing_people = {
        person for row in testing for person in (row["person1_id"], row["person2_id"])
    }
    overlap = training_people & testing_people
    if overlap:
        sample = ", ".join(sorted(overlap)[:5])
        raise ValueError(
            "Training and test splits must contain different identities; "
            f"overlap includes: {sample}"
        )


def _score_pairs(
    rows: list[dict[str, Any]],
    model_name: str,
) -> tuple[list[int], list[float], list[float], list[list[str]]]:
    labels: list[int] = []
    distances: list[float] = []
    timings_ms: list[float] = []
    quality_groups: list[list[str]] = []

    for row in rows:
        try:
            first = _prepare_local_image(row["image1"])
            second = _prepare_local_image(row["image2"])
            started = time.perf_counter()
            if model_name == "LegacyArcFace":
                first_embedding = _legacy_embedding(row["image1"])
                second_embedding = _legacy_embedding(row["image2"])
            else:
                first_embedding = generate_embedding(first.aligned_bgr, model_name)
                second_embedding = generate_embedding(second.aligned_bgr, model_name)
            score = compare_embeddings(first_embedding, second_embedding)
        except (OSError, ValueError, KeyError) as exc:
            raise ValueError(
                f"Pair at manifest line {row['line_number']} failed for {model_name}: {exc}"
            ) from exc

        labels.append(row["label"])
        distances.append(score["cosine_distance"])
        timings_ms.append((time.perf_counter() - started) * 1000)
        quality_groups.append(_quality_conditions(first, second))
    return labels, distances, timings_ms, quality_groups


def _quality_conditions(first: PreparedFace, second: PreparedFace) -> list[str]:
    tags: set[str] = set()
    images = (first, second)
    if all(image.quality["usable"] for image in images):
        tags.add("all_usable")
    else:
        tags.add("contains_low_quality_image")

    for image in images:
        quality = image.quality
        pose = quality["pose"]
        if float(quality["blur_variance"]) < MIN_BLUR_VARIANCE:
            tags.add("blurred")
        if (
            float(quality["brightness"]) < MIN_BRIGHTNESS
            or float(quality["brightness"]) > MAX_BRIGHTNESS
            or float(quality["contrast"]) < MIN_CONTRAST
            or float(quality["underexposed_fraction"]) > MAX_EXPOSURE_FRACTION
            or float(quality["overexposed_fraction"]) > MAX_EXPOSURE_FRACTION
        ):
            tags.add("lighting_or_contrast")
        if max(
            abs(float(pose["pitch_degrees"])),
            abs(float(pose["yaw_degrees"])),
        ) > MAX_POSE_DEGREES:
            tags.add("pose")
        if min(int(quality["face_width"]), int(quality["face_height"])) < MIN_FACE_SIDE:
            tags.add("low_resolution")
        if float(image.alignment["reprojection_error_pixels"]) > MAX_ALIGNMENT_ERROR:
            tags.add("alignment")
    return sorted(tags)


def _legacy_embedding(image_path: str) -> np.ndarray:
    image = cv2.imdecode(np.frombuffer(Path(image_path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Unable to decode image: {image_path}")
    height, width = image.shape[:2]
    largest_side = max(height, width)
    if largest_side > 640:
        scale = 640.0 / largest_side
        image = cv2.resize(
            image,
            (int(width * scale), int(height * scale)),
            interpolation=cv2.INTER_AREA,
        )
    try:
        representations = DeepFace.represent(
            img_path=image,
            model_name="ArcFace",
            detector_backend="opencv",
            enforce_detection=True,
            align=True,
            normalization="base",
        )
    except ValueError:
        representations = DeepFace.represent(
            img_path=image,
            model_name="ArcFace",
            detector_backend="retinaface",
            enforce_detection=True,
            align=True,
            normalization="base",
        )
    if not representations:
        raise ValueError(f"Legacy ArcFace did not produce an embedding for {image_path}")
    return np.asarray(representations[0]["embedding"], dtype=np.float64)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _quality_metrics(
    labels: list[int],
    distances: list[float],
    groups: list[list[str]],
    threshold: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    labels_array = np.asarray(labels, dtype=np.int8)
    distances_array = np.asarray(distances, dtype=np.float64)
    for group in (
        "all_usable",
        "contains_low_quality_image",
        "blurred",
        "lighting_or_contrast",
        "pose",
        "low_resolution",
        "alignment",
    ):
        selected = np.asarray([group in tags for tags in groups], dtype=bool)
        group_labels = labels_array[selected]
        group_distances = distances_array[selected]
        group_result: dict[str, Any] = {"pair_count": int(np.sum(selected))}
        if group_result["pair_count"] and len(np.unique(group_labels)) == 2:
            group_result.update(evaluate_threshold(group_labels, group_distances, threshold))
        else:
            group_result["metrics"] = None
        result[group] = group_result
    return result


def _plot_roc(
    path: Path,
    series: dict[str, tuple[list[int], list[float]]],
) -> None:
    figure, axis = plt.subplots()
    for name, (labels, distances) in series.items():
        fpr, tpr, _ = roc_curve(labels, -np.asarray(distances), pos_label=1)
        axis.plot(fpr, tpr, label=f"{name} (AUC {auc(fpr, tpr):.3f})")
    axis.plot([0, 1], [0, 1], linestyle="--", color="gray")
    axis.set(xlabel="False acceptance rate (FAR)", ylabel="True acceptance rate (TPR)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def _plot_far_frr(path: Path, series: dict[str, dict[str, Any]]) -> None:
    figure, axis = plt.subplots()
    for name, result in series.items():
        roc = result["training_calibration"]["roc"]
        axis.plot(
            roc["distance_threshold"],
            roc["false_positive_rate"],
            label=f"{name} FAR",
        )
        axis.plot(
            roc["distance_threshold"],
            [1.0 - value for value in roc["true_positive_rate"]],
            linestyle="--",
            label=f"{name} FRR",
        )
    axis.set(
        xlabel="Cosine-distance threshold selected from training data",
        ylabel="Rate",
        ylim=(0, 1),
    )
    axis.legend()
    figure.tight_layout()
    figure.savefig(path)
    plt.close(figure)


def run_benchmark(
    training_manifest: Path,
    test_manifest: Path,
    output_dir: Path,
    *,
    models: list[str],
    criterion: CalibrationCriterion,
    max_far: float | None,
) -> dict[str, Any]:
    unknown_models = sorted(set(models).difference(BENCHMARK_MODELS))
    if unknown_models:
        raise ValueError(f"Unsupported models: {', '.join(unknown_models)}")
    training = _read_manifest(training_manifest)
    testing = _read_manifest(test_manifest)
    _validate_disjoint_people(training, testing)
    output_dir.mkdir(parents=True, exist_ok=True)
    calibration_dir = output_dir / "calibrations"
    calibration_dir.mkdir(parents=True, exist_ok=True)

    summary: dict[str, Any] = {
        "preprocessing_version": PREPROCESSING_VERSION,
        "training_pair_count": len(training),
        "test_pair_count": len(testing),
        "training_manifest_sha256": _sha256(training_manifest),
        "test_manifest_sha256": _sha256(test_manifest),
        "models": {},
    }
    test_roc_series: dict[str, tuple[list[int], list[float]]] = {}

    for model_name in models:
        initialization_started = time.perf_counter()
        load_recognition_model("ArcFace" if model_name == "LegacyArcFace" else model_name)
        initialization_ms = (time.perf_counter() - initialization_started) * 1000
        training_labels, training_distances, training_times, _ = _score_pairs(
            training, model_name
        )
        test_labels, test_distances, test_times, test_quality_groups = _score_pairs(
            testing, model_name
        )
        calibration = calibrate_threshold(
            training_labels,
            training_distances,
            criterion=criterion,
            max_far=max_far,
        )
        evaluation = evaluate_threshold(
            test_labels,
            test_distances,
            calibration["threshold"],
        )
        test_fpr, test_tpr, _ = roc_curve(test_labels, -np.asarray(test_distances), pos_label=1)
        test_fnr = 1.0 - test_tpr
        test_eer_index = int(np.argmin(np.abs(test_fpr - test_fnr)))
        model_results = {
            "model_version": recognition_model_version(
                "ArcFace" if model_name == "LegacyArcFace" else model_name
            ),
            "model_initialization_ms": initialization_ms,
            "training_calibration": calibration,
            "test_evaluation": {
                **evaluation,
                "auc": float(auc(test_fpr, test_tpr)),
                "eer": float((test_fpr[test_eer_index] + test_fnr[test_eer_index]) / 2.0),
                "quality_condition_breakdown": _quality_metrics(
                    test_labels,
                    test_distances,
                    test_quality_groups,
                    calibration["threshold"],
                ),
            },
            "timing_ms_per_pair": {
                "training_mean": float(np.mean(training_times)),
                "training_p50": float(np.median(training_times)),
                "test_mean": float(np.mean(test_times)),
                "test_p50": float(np.median(test_times)),
                "scope": "embedding inference and distance calculation; preprocessing is cached",
            },
        }
        summary["models"][model_name] = model_results
        test_roc_series[model_name] = (test_labels, test_distances)

        if model_name == "ArcFace":
            calibration_payload = {
                "model": model_name,
                "model_version": recognition_model_version(model_name),
                "preprocessing_version": PREPROCESSING_VERSION,
                "threshold": calibration["threshold"],
                "criterion": calibration["criterion"],
                "target_far": calibration["target_far"],
                "training_manifest_sha256": summary["training_manifest_sha256"],
                "test_manifest_sha256": summary["test_manifest_sha256"],
                "training_calibration": calibration,
                "independent_test_evaluation": model_results["test_evaluation"],
            }
            (calibration_dir / f"{model_name}.json").write_text(
                json.dumps(calibration_payload, indent=2, allow_nan=False),
                encoding="utf-8",
            )

    _plot_roc(output_dir / "test_roc.png", test_roc_series)
    _plot_far_frr(output_dir / "far_frr.png", summary["models"])
    (output_dir / "benchmark_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Calibrate and independently evaluate face models on local labeled pairs."
    )
    parser.add_argument("--train", type=Path, required=True, help="Training-pairs CSV")
    parser.add_argument("--test", type=Path, required=True, help="Independent test-pairs CSV")
    parser.add_argument("--output", type=Path, required=True, help="Output report directory")
    parser.add_argument(
        "--models",
        nargs="+",
        choices=BENCHMARK_MODELS,
        default=list(BENCHMARK_MODELS),
    )
    criterion = parser.add_mutually_exclusive_group(required=True)
    criterion.add_argument(
        "--max-far",
        type=float,
        help="Choose the highest-TPR threshold whose training FAR is no greater than this value",
    )
    criterion.add_argument(
        "--eer",
        action="store_true",
        help="Choose the training threshold where FAR and FRR are closest",
    )
    args = parser.parse_args()
    if args.max_far is not None and not 0.0 <= args.max_far <= 1.0:
        parser.error("--max-far must be between 0 and 1")
    result = run_benchmark(
        args.train,
        args.test,
        args.output,
        models=args.models,
        criterion="max_far" if args.max_far is not None else "eer",
        max_far=args.max_far,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
