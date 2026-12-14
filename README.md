# RoadSign-OCR

**Company PC setup, step by step:** [STEPS.md](STEPS.md). **Demo video:** [docs/demo.mp4](docs/demo.mp4)

A CPU-first, memory-conscious prototype for road-sign text analysis. The current
phases cover project configuration, validated image loading, image-quality
analysis, individually selectable preprocessing operations, single-image
PaddleOCR inference, evaluation against verified ground truth, resumable batch
processing, reports with charts, and a local web application (React and FastAPI).

## Requirements

- Python 3.11
- Dependencies listed in `requirements.txt`
- Node.js 22.22.2+, 24.15+ or 26+, only for the web application

Install the current phase's dependencies in a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Ubuntu, use `source .venv/bin/activate` after creating the environment.

## Current functionality

- `AppConfig` centralizes project paths and small-batch defaults.
- `load_image(path)` validates supported extensions and file signatures, rejects
  unreadable/corrupt images, and supports Unicode paths on Windows.
- `QualityAnalyzer` measures dimensions, grayscale mean brightness,
  grayscale standard deviation (contrast), and Laplacian variance (blur).
- Quality labels are `GOOD`, `MODERATE`, `BLURRY`, `LOW_RESOLUTION`, `DARK`,
  and `INVALID`. Numeric thresholds can be customized with `QualityThresholds`.
- `Preprocessor` creates an independent variant using one selected method:
  `original`, `grayscale`, `clahe`, `denoise`, `sharpen`,
  `adaptive_threshold`, `deskew`, or `upscale`.
- Preprocessing parameters are configurable with `PreprocessingConfig` and
  included in `AppConfig.preprocessing`.
- `PaddleOCREngine` uses the PaddleOCR 3.x `PaddleOCR.predict` API and returns
  normalized text regions, polygon boxes, and OCR confidence scores.
- OCR settings are configurable with `OCRConfig` and included in `AppConfig.ocr`.
- `evaluate` scores stored OCR output with CER, WER, and exact-match accuracy,
  and `write_report` saves a comparison report.
- `python -m roadsign_ocr batch` runs OCR on a folder, saving results as it goes.
- `python -m roadsign_ocr report` turns batch results into reports and charts.
- `roadsign_ocr.api` serves the same features to the React web application.
- Input images are only read; they are never modified or automatically deleted.

Low-resolution, dark, blurry, and low-contrast conditions can coexist. The
report includes all detected `issues` and gives one primary quality label,
prioritizing low resolution, then darkness, then blur.

## Preprocessing usage

Select one method per call to compare variants without applying filters
blindly. The operations take a decoded OpenCV/NumPy image and do not write files:

```python
from roadsign_ocr import (
    PreprocessingConfig,
    PreprocessingMethod,
    Preprocessor,
)
from roadsign_ocr.image_loader import load_image

image = load_image("data/input/sign.png")
processor = Preprocessor(PreprocessingConfig())

original = processor.apply(image, PreprocessingMethod.ORIGINAL)
gray = processor.apply(image, PreprocessingMethod.GRAYSCALE)
enhanced = processor.apply(image, PreprocessingMethod.CLAHE)
binary = processor.apply(image, PreprocessingMethod.ADAPTIVE_THRESHOLD)
deskewed = processor.apply(image, PreprocessingMethod.DESKEW)
larger = processor.apply(image, PreprocessingMethod.UPSCALE)
```

`denoise` applies OpenCV non-local means denoising; `sharpen` uses an
unsharp-mask operation. CLAHE adjusts grayscale images directly and adjusts
color-image lightness while retaining chroma. Deskew estimates near-horizontal
line angles with a Hough transform and returns a copy unchanged when it does not
detect sufficient skew. Upscaling runs only when the shorter image dimension is
below its configured trigger and respects a maximum output dimension. These
transforms are alternatives; choose based on inspection and later evaluation.

Non-original methods accept `uint8` and `uint16`; 16-bit inputs are reduced to
8-bit by taking their high byte. Grayscale conversion and adaptive thresholding
return single-channel images. Preprocessing is a visual transformation only:
no OCR improvement or recovered text is implied without ground-truth evaluation.
Invalid input and OpenCV operation failures raise `PreprocessingError`.

## PaddleOCR installation and compatibility

The OCR integration is pinned to PaddleOCR 3.8.0 and PaddlePaddle 3.3.1,
configured for CPU inference by default. Official package metadata lists
Python 3.9–3.13 and Linux/Windows support for PaddleOCR. PyPI provides
PaddlePaddle 3.3.1 wheels for CPython 3.11 on both Windows x64 and Linux x86_64.
Use a 64-bit Python 3.11 environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On Ubuntu:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

PaddleOCR downloads its selected detection and recognition model files when the
engine is first initialized, so that first use requires network access. No GPU
package is installed by these requirements. The integration uses the official
PaddleOCR 3.x interface: `PaddleOCR(device="cpu", engine="paddle", ...)` and
`predict(image)`. It reads `rec_texts`, `rec_scores`, and `rec_polys`
from the returned dictionary-like result object. Optional document
orientation, unwarping, and text-line orientation models are disabled by
default to reduce additional model use.

CPU-specific defaults in `OCRConfig`:

- `enable_mkldnn=False`: PaddleOCR enables oneDNN on CPU by default, but with the
  pinned PaddlePaddle 3.3.1 on Windows every inference then fails with
  `NotImplementedError: ConvertPirAttribute2RuntimeAttribute`.
- English uses `PP-OCRv6_small_det` and `PP-OCRv6_small_rec` rather than
  PaddleOCR's slower "medium" default. Set both `text_detection_model_name` and
  `text_recognition_model_name` to choose others. Other languages use PaddleOCR's
  default models for that language, which can be considerably heavier.
- `text_det_max_side_len=960` downsizes large images for detection only, bounding
  time and memory. Raise it if small or distant text in large photos is missed.

If an existing environment contains `opencv-python-headless`, uninstall it before
installing the requirements: it and `opencv-contrib-python` (required by
PaddleOCR's pipeline) both provide the `cv2` package and must not coexist.

## Single-image OCR

The engine initializes lazily on the first valid image and reuses the same
model for subsequent calls. It accepts a file path, an image from `load_image`,
or a selected preprocessing output:

```python
from roadsign_ocr import (
    OCRConfig,
    PaddleOCREngine,
    PreprocessingMethod,
    Preprocessor,
)
from roadsign_ocr.image_loader import load_image

image = load_image("data/input/sign.png")
processed = Preprocessor().apply(image, PreprocessingMethod.CLAHE)

ocr = PaddleOCREngine(OCRConfig(lang="en", device="cpu"))
result = ocr.process(
    processed,
    image_name="sign.png",
    preprocessing_method="clahe",
)

if result.error_info:
    print(result.error_info)
else:
    print(result.extracted_text)
    for region in result.regions:
        print(region.text, region.bounding_box, region.confidence)
```

`OCRResult.confidence` is the mean of returned recognition confidences, not an
accuracy estimate. `confidence_scores` and `bounding_boxes` remain aligned with
the individual `regions`; blank regions are excluded from the mean.
`processing_time` (seconds) excludes one-time model loading, which is reported by
`PaddleOCREngine.initialization_time`. Invalid input, initialization failure, inference
failure, and empty OCR output are represented explicitly in the result.

PaddleOCR 3.x replaces the older `ocr.ocr(...)` inference examples with
`predict(...)`; this integration uses only the current API. Model loading is not
tested against downloaded weights in the unit suite, and no real-image OCR
accuracy is claimed. PaddlePaddle wheel availability depends on the exact
Python/platform combination; use the [official PaddlePaddle install guide](https://www.paddlepaddle.org.cn/install/quick)
if a platform-specific wheel cannot be resolved. For API and platform details,
see the [official PaddleOCR 3.x OCR guide](https://www.paddleocr.ai/latest/en/version3.x/pipeline_usage/OCR.html),
[PaddleOCR quick start](https://paddlepaddle.github.io/PaddleOCR/latest/en/quick_start.html),
and [PaddlePaddle Windows CPU install guide](https://www.paddlepaddle.org.cn/documentation/docs/en/install/pip/windows-pip_en.html).

## Batch processing

Only process images you are authorized to use. OCR runs locally, but results and
logs contain the recognized text, file names, and folder paths.

PowerShell, from the project root:

```powershell
$env:PYTHONPATH = "src"

# Original images only; results go to outputs\batch
.\.venv\Scripts\python.exe -m roadsign_ocr batch --input data\input

# Compare preprocessing methods, in another output folder
.\.venv\Scripts\python.exe -m roadsign_ocr batch --input data\input --output outputs\batch-compare --methods original clahe upscale

# Continue after an interruption: repeat the same command with --resume
.\.venv\Scripts\python.exe -m roadsign_ocr batch --input data\input --resume

# Add an accuracy report from manually verified text
.\.venv\Scripts\python.exe -m roadsign_ocr batch --input data\input --resume --ground-truth data\ground_truth\ground_truth.csv
```

Ubuntu, from the project root:

```bash
export PYTHONPATH=src

.venv/bin/python -m roadsign_ocr batch --input data/input
.venv/bin/python -m roadsign_ocr batch --input data/input --output outputs/batch-compare --methods original clahe upscale
.venv/bin/python -m roadsign_ocr batch --input data/input --resume
.venv/bin/python -m roadsign_ocr batch --input data/input --resume --ground-truth data/ground_truth/ground_truth.csv
```

| Option | Effect |
| --- | --- |
| `--output` | Results folder; it must be outside the input folder |
| `--methods` | One or more preprocessing methods; each adds a full OCR pass |
| `--batch-size` | Images between `summary.json` updates (default 4) |
| `--recursive` | Include subfolders; names become relative, such as `north/sign.png` |
| `--resume` | Continue the run in the output folder |
| `--overwrite` | Delete that run's result files and start again |
| `--process-duplicates` | Run OCR on byte-identical files too |
| `--ground-truth` | Write `evaluation.*` reports when the run completes |

Exit codes: 0 all images done, 1 some images failed, 2 the run could not start or
finish, 130 interrupted.

Output files:

| File | Contents |
| --- | --- |
| `results.jsonl` | One record per image, saved to disk as soon as it finishes |
| `results.csv` | One row per image and method, for spreadsheets |
| `results.json` | Full records, including text boxes and quality metrics |
| `errors.csv` | Every failed or unsupported file, with the reason |
| `summary.json` | Run status, counts, and timings |
| `batch.log` | Timestamped log |
| `run.json` | Settings used, checked when resuming |

How it behaves:

- **Memory:** one image is decoded at a time and one OCR engine is reused. Only
  file names, hashes, and short statistics are kept for the whole folder. Batch
  size therefore does not change memory use.
- **Interruptions:** Ctrl+C saves all output files and stops. After a crash or
  power loss, `results.jsonl` still has every finished image; `--resume` discards
  a half-written last record and rebuilds the other files. The image in progress
  is processed again.
- **Resuming:** finished images are skipped unless their content changed. Failed
  images are tried again. Different OCR settings, methods, or PaddleOCR versions
  are refused, because the results would not be comparable.
- **Existing output** is never replaced without `--resume` or `--overwrite`.
  `--resume` also refreshes that run's evaluation report.
- **Duplicates** (same SHA-256) are recorded with `duplicate_of` and not read
  again. For evaluation, list the file that was read, not its copies.
- **Problem files** are recorded as `FAILED` or `UNSUPPORTED` and the run
  continues. If the OCR engine itself cannot start, the run stops.
- **Accuracy** is calculated only with `--ground-truth`, only for images listed
  there, and only once the run completes.
- **Text boxes** use the coordinates of the processed image, whose size is stored
  beside them. This matters for `upscale` and `deskew`.

## Reports and charts

Run a batch first, then create a report from its results. OCR is not run again,
and the batch folder is only read.

PowerShell, from the project root:

```powershell
$env:PYTHONPATH = "src"

# Report on outputs\batch; saved in outputs\reports\batch
.\.venv\Scripts\python.exe -m roadsign_ocr report

# Include accuracy, using manually verified text
.\.venv\Scripts\python.exe -m roadsign_ocr report --ground-truth data\ground_truth\ground_truth.csv

# Another batch folder, replacing its earlier report and annotating up to 20 images
.\.venv\Scripts\python.exe -m roadsign_ocr report --batch outputs\batch-compare --overwrite --max-images 20
```

Ubuntu, from the project root:

```bash
export PYTHONPATH=src

.venv/bin/python -m roadsign_ocr report
.venv/bin/python -m roadsign_ocr report --ground-truth data/ground_truth/ground_truth.csv
.venv/bin/python -m roadsign_ocr report --batch outputs/batch-compare --overwrite --max-images 20
```

| Output | Contents |
| --- | --- |
| `report.md` | Main report, with charts and links to the images |
| `report.json` | The same results as data |
| `summary.csv` | One row per preprocessing method |
| `review.csv` | Every image that a person should check, with the reasons |
| `charts/` | Quality, confidence, time, and (with ground truth) accuracy charts |
| `annotated/` | Each image with numbered text boxes, per method |
| `comparisons/` | Original beside processed versions, if other methods were run |
| `evaluation.*` | Detailed accuracy report, with ground truth only |

- **Accuracy** appears only with `--ground-truth`; otherwise the report says that
  it was not calculated. Confidence is always labelled as the engine's own score.
- **Manual review** lists images where OCR failed or found no text, a text region
  has confidence below `--review-below` (default 0.8), methods disagree, or the
  text differs from ground truth. The cutoff is a convenience, not a measured
  error threshold, and images that are not listed can still be wrong.
- **Annotated images** are limited to `--max-images` (default 100), taking images
  that need review first. An original that was changed, moved, or deleted since the
  batch run is listed as skipped instead of being drawn with the wrong boxes.
- **Earlier reports** are kept unless `--overwrite` is given. The new report
  replaces the old one only after it has been built completely, and other files in
  the folder are left alone.
- **Reproducible:** reports contain no timestamps, so the same results and software
  versions give identical files.

## Web application

The React interface in `frontend/` talks to a FastAPI backend that reuses the
modules described here. Everything runs on this computer; images are not sent to
any external service. The first OCR run downloads the PaddleOCR models if they
are not already cached.

### Start it on Windows

Terminal 1, PowerShell, from the project root. Start the backend:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m uvicorn roadsign_ocr.api:app --app-dir src --host 127.0.0.1 --port 8000
```

Terminal 2, PowerShell, from the project root. Start the frontend:

```powershell
cd frontend
npm install
npm run dev
```

The two install commands are only needed the first time and after an update.
Press Ctrl+C in each terminal to stop.

| What | Address |
| --- | --- |
| Web application | http://localhost:5173 |
| Backend | http://127.0.0.1:8000 |
| API documentation | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/api/health |

Run one backend process only: do not add `--workers`. Each process would load its
own OCR model. The model loads on the first reading, not at startup.

The API has no login. Keep it on `127.0.0.1`; do not expose it to a network.

### Pages

- **Dashboard**: totals over every batch, image quality, and accuracy status.
- **Sign classes**: every class folder of a sign dataset, all its images, and the
  text in them (see [below](#see-every-class-and-image-in-the-web-application)).
- **Single image**: OCR for one image, with text boxes, confidence, and downloads.
  These readings are not stored.
- **Batch processing**: upload files or a folder, follow progress, stop, and resume.
  Stopping takes effect after the current image.
- **Reports**: charts, annotated images, and CSV, JSON, Markdown, or ZIP downloads.
  Replacing an existing report asks for confirmation.
- **Manual review**: flagged images, with a place to type the correct text.

Accuracy appears only when `data/ground_truth/ground_truth.csv` contains verified
text for the images (see [OCR evaluation](#ocr-evaluation)). Corrections are saved
in `data/corrections/` and never change ground-truth files. To use them as ground
truth, export the CSV, check it, and copy the rows yourself.

Uploaded batch images are kept in `data/uploads/` so that jobs can be resumed and
reviewed. Nothing deletes them automatically.

### Configuration

The backend reads these optional environment variables. Set them in terminal 1
before starting it; `.env` files are not loaded.

| Variable | Default |
| --- | --- |
| `ROADSIGN_OCR_MAX_UPLOAD_MB` (one image) | 20 |
| `ROADSIGN_OCR_MAX_BATCH_UPLOAD_MB` | 500 |
| `ROADSIGN_OCR_MAX_BATCH_FILES` | 500 |
| `ROADSIGN_OCR_MAX_IMAGE_MEGAPIXELS` | 50 |
| `ROADSIGN_OCR_SIGN_WORKERS` (OCR processes for that dataset) | automatic |
| `ROADSIGN_OCR_DATASET` (folder that holds the class folders) | none |
| `ROADSIGN_OCR_CORS_ORIGINS` (comma-separated) | `http://localhost:5173,http://127.0.0.1:5173` |

```powershell
$env:ROADSIGN_OCR_MAX_UPLOAD_MB = "40"
```

If the backend uses another port, copy `frontend\.env.example` to
`frontend\.env.local`, change `ROADSIGN_BACKEND_URL`, and restart `npm run dev`.

### Production build

```powershell
cd frontend
npm run build
```

This creates `frontend/dist`. When that folder exists at startup, the backend also
serves the web application at http://127.0.0.1:8000, so terminal 2 is not needed.
Restart the backend after the first build.

### Troubleshooting

- **"Cannot reach the backend"**: check that terminal 1 is running
  and open the health check address.
- **`Activate.ps1` is blocked**: run `Set-ExecutionPolicy -Scope Process RemoteSigned`
  in that terminal, or use `.\.venv\Scripts\python.exe` instead of `python`.
- **Port 8000 is in use**: choose another `--port` and set `ROADSIGN_BACKEND_URL`.
- **Port 5173 is in use**: close the other development server. The port is fixed
  because the backend accepts only the listed addresses.
- **The first reading is slow**: the OCR model is loading. Later readings are faster.
- **A batch shows as Stopped**: it was stopped, or the backend closed. Select Resume;
  finished results are kept.
- **A report is marked as outdated**: results or ground truth changed after it was
  created. Select Rebuild report.

## OCR on sign-class folders

For a dataset sorted into class folders such as `speed_limit_50` and
`direction_board_green`. Folder names may use capital or small letters. The command
copies a random sample, reads it, and never changes the dataset.

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m roadsign_ocr signs --dataset D:\path\to\sorted --per-class 10
```

On Ubuntu, the script also creates the virtual environment the first time:

```bash
bash scripts/run_signs.sh "/path/to/sorted" 10
```

Results are in `outputs/signs/`:

- `report.html`: one file with every tested image, its text, and totals.
- `sign_text.csv`: the same results for Excel, with distances and highway numbers.
- `ground_truth.csv`: type the correct text for each image here, then run the same
  command again. Accuracy is added without repeating OCR.

By default it reads 4 text-board classes and 13 speed limits. Speed limits are also
checked against the folder name; a different number means either the OCR or the
folder is wrong. Use `--classes` for other folders, with a new `--output` folder.
The default `hindi-marathi` model also reads English; use `--language english` for
English-only signs.

### Ubuntu and VS Code

```bash
git clone <repository address>
code RoadSign-OCR
```

Open two terminals in VS Code (or use **Terminal > Run Task > Backend**, then
**Frontend**):

```bash
# Terminal 1: backend. Installs the Python packages the first time.
bash scripts/start_app.sh "/path/to/sorted"

# Terminal 2: frontend
cd frontend && npm install && npm run dev
```

Open http://localhost:5173/#/signs. Without Node.js, skip terminal 2 and use
http://127.0.0.1:8000/#/signs, which serves the build in `frontend/dist`. Run
`npm run build` after changing the frontend.

### See every class and image in the web application

On Ubuntu, this starts the application and opens it in the browser. Node.js is not
needed when `frontend/dist` is included:

```bash
bash scripts/start_app.sh "/path/to/sorted"
```

On Windows, from the project root:

```powershell
$env:ROADSIGN_OCR_DATASET = "D:\path\to\sorted"
.\.venv\Scripts\python.exe -m uvicorn roadsign_ocr.api:app --app-dir src --port 8000
```

Then open http://127.0.0.1:8000/#/signs.

- The dataset is read where it is: nothing is uploaded, copied, or changed. All
  classes and images can be browsed at once, before any OCR.
- **Read all images** takes one random image from each class in turn, so every class
  gets its first results early. Stop and continue at any time; closing the
  application also keeps finished results. A full run can take many hours.
- To check one class, open it and select **Read this class now**. It is read before
  the others, also when OCR is already running.
- Several OCR processes run at once, each with its own model (about 400 MB). The
  number follows the processors and free memory of the computer; set
  `ROADSIGN_OCR_SIGN_WORKERS` to choose it.
- Each class gets a suggestion. Set the **Final decision** after looking at the
  images; it is saved in `data/sign_classes.json`.
- Both lists can be downloaded as CSV.
- With a dataset connected, the whole application uses the model that reads
  Marathi, Hindi, and English. Batches started with the English model cannot be
  resumed in that mode.
- Results are shared with `scan_classes.sh all`. Run only one of them at a time.

### Find which classes contain text

`scan` looks through every class folder and suggests which classes need OCR. Start
with a sample, then leave out `--per-class` to read every image. A full run can take
many hours; Ctrl+C stops it safely and the same command continues it.

```bash
bash scripts/scan_classes.sh 30     # 30 random images per class
bash scripts/scan_classes.sh all    # every image
```

Results are in `outputs/signs_scan_30/` or `outputs/signs_scan_all/`: `report.html`,
`classes.csv`, and `images_with_text.csv`. The suggestions need a person's check:
OCR can miss blurry text or read a symbol as text.

## OCR evaluation

Evaluation never runs OCR: it compares `OCRPrediction` records with a UTF-8 CSV
of text that a person has checked against each image:

```csv
image_name,ground_truth_text
sign_001.png,STOP
sign_002.png,"MAIN ST., EXIT 14"
```

Names must exactly match the image file name, including case, and text containing
commas must be quoted. Write the words in the order they are read on the sign.
Never fill this file with OCR output: the code cannot tell whether text was
manually verified. Save it as, for example, `data/ground_truth/ground_truth.csv`
(git-ignored).

```python
from roadsign_ocr import (
    AppConfig, OCRPrediction, PaddleOCREngine, Preprocessor, QualityAnalyzer,
    evaluate, load_ground_truth, load_image, write_report,
)

config = AppConfig()
path = config.input_dir / "sign_001.png"
image = load_image(path)
quality = QualityAnalyzer(config.quality_thresholds).analyze(image).image_quality
engine = PaddleOCREngine(config.ocr)
preprocessor = Preprocessor(config.preprocessing)

predictions = [
    OCRPrediction.from_ocr_result(
        engine.process(preprocessor.apply(image, method), path.name, method),
        quality_label=quality,
    )
    for method in ("original", "clahe")
]
truth = load_ground_truth(config.ground_truth_dir / "ground_truth.csv")
report = evaluate(predictions, truth, config.evaluation)
write_report(report, config.reports_dir)
```

This writes `evaluation.md`, `evaluation.json`, and `evaluation_samples.csv`.
Existing reports are kept unless `overwrite=True` is passed. Reports contain no
timestamps, so identical inputs give identical files; the ground-truth SHA-256 and
normalization settings are recorded.

How results are calculated:

- **Normalization:** both texts get Unicode NFKC, case folding, and collapsed
  whitespace. Punctuation counts unless `ignore_punctuation=True`. Reports keep
  the original text as well.
- **CER and WER:** edit distance divided by reference length, in characters
  (including spaces) or words. Group values divide total errors by total length;
  the per-image mean is also shown. Extra text can push either above 100%.
- **Exact match accuracy:** the share of images whose normalized texts are equal.
- **Failed** (engine error) and **unreadable** (no text returned) samples are
  listed and scored as if all text had been missed.
- **Quality groups** use the label you supply, normally that of the original
  image, and are reported separately for each preprocessing method.
- **Preprocessing comparisons** use only images scored with both the original and
  the method.
- **Confidence** is summarized separately and is never used as accuracy.

Rows with a blank name, blank text, wrong column count, or conflicting duplicates
are excluded and listed. Blank text means "not verified", so signs without any
text cannot currently be evaluated. Images without usable ground truth are listed
but never scored. A missing file, wrong header, or non-UTF-8 file raises
`EvaluationError`, as do duplicate predictions for the same image and method.

## Run focused tests

From the project root:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

Frontend tests, from `frontend/`:

```powershell
npm test
```

The tests use generated image fixtures in temporary directories; no private or
company images are required.

## Quality metric notes

Brightness is the mean grayscale intensity on a 0–255 scale. Contrast is the
standard deviation on the same scale. Blur is Laplacian variance; lower values
often indicate blur, but this heuristic depends on image content and resolution.
These are triage signals, not measures of OCR accuracy and not evidence that
text was recovered.
