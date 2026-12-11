# FaceCompare

FaceCompare is a FastAPI service for comparing two face images. It has a legacy
`/verify` endpoint and a quality-aware `/compare` endpoint. A comparison score is
not a probability that two images belong to the same person.

## Run locally

Use Python 3.12 or another version supported by the installed model dependencies:

```powershell
cd "C:\Users\SADA SAICHARAN\Downloads\facecompare"
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8 = "1"
python -m uvicorn app:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/docs> to use the API. The first request may download
model weights if they are not already cached.

Install dependencies into the virtual environment with:

```powershell
python -m pip install -r requirements.txt
```

## API endpoints

### `POST /verify` (legacy)

This endpoint keeps its prior request and response fields for existing clients.
It still uses the legacy default cosine-distance threshold (`0.35`) when no
threshold is provided. That value is not a calibrated accuracy claim.

### `POST /compare`

This endpoint accepts direct image URLs and an optional recognition model:

```json
{
  "url1": "https://example.test/face-one.jpg",
  "url2": "https://example.test/face-two.webp",
  "recognition_model": "ArcFace"
}
```

The recognition model is the existing pretrained DeepFace `ArcFace`. It is a
face-recognition model, not an LLM; it compares the two supplied images during
inference and does not train on them. Images are orientation-corrected, decoded
as RGB, detected with RetinaFace, and five-point aligned before embeddings are
calculated. The response includes `match_percentage` (also available as
`similarity_percent` for compatibility), cosine similarity and distance,
Euclidean distances, image quality details,
face detection and alignment metadata, processing time, and warnings. The
percentage is a display transform of cosine similarity, not accuracy or a
probability.

`decision` is `INCONCLUSIVE` until the selected model has a compatible
calibration file. It is also `INCONCLUSIVE` for detection, alignment, embedding,
or quality failures. Otherwise it is `MATCH` or `NO MATCH` based on the
calibrated cosine-distance threshold. Missing measurements are returned as
`null`, not as placeholder values.

The current image-quality diagnostics do not include a validated facial
occlusion detector. The response warns that occlusion was not assessed.
Head-pose estimates are approximate five-point `solvePnP` estimates and should
be validated for the intended deployment. Do not treat either warning or the
identity similarity score as a certified accuracy or probability.

## Calibration and model benchmarking

No labeled validation dataset is included in this repository, so no ROC/AUC,
FAR/FRR, EER, or accuracy result is claimed. A pair of images is enough to get
an ArcFace similarity score, but not enough to establish a statistically
validated threshold. To calibrate and independently evaluate ArcFace against
the legacy ArcFace configuration, prepare two CSV manifests with the columns:

```text
image1,image2,label,person1_id,person2_id
```

Use image paths relative to the CSV file. `label` must be `genuine` or
`impostor`. Genuine pairs must have the same person ID in both ID columns;
impostor pairs must have different IDs. The identities in training and test
manifests must be disjoint. Use consented data and keep the manifests and images
local.

Choose the operating point explicitly: specify either a maximum false
acceptance rate (`--max-far`) or the equal-error-rate threshold (`--eer`). For
example:

```powershell
python benchmark_models.py `
  --train "C:\data\train_pairs.csv" `
  --test "C:\data\test_pairs.csv" `
  --output "C:\data\facecompare_report" `
  --max-far 0.001
```

The script uses the same disjoint-identity splits for both configurations and
writes `benchmark_summary.json`, ROC and FAR/FRR plots, and an ArcFace
calibration JSON beneath the output folder. Review the independent test
metrics before deploying the threshold. To enable calibrated decisions from
`/compare`, copy `calibrations\ArcFace.json` into the project's `calibrations`
directory.
The API checks both the preprocessing identifier and recognition-library
version before using it.

The required `onnxruntime` package supports CPU inference. GPU inference is
optional and requires a compatible GPU, driver, and ONNX Runtime GPU provider;
the application does not require GPU hardware.

## Tests

Run the unit tests with:

```powershell
python -m unittest discover -s tests -v
```

The tests use generated non-identifying images and synthetic embeddings. A real
benchmark requires a separate consented, labeled dataset.
# face-compare
