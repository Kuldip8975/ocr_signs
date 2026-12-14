"""OCR prototype for a dataset sorted into one folder per road-sign class.

Copies a small random sample of the classes that carry text, runs the existing
batch OCR on the copies, and writes a table and a single-file HTML report.
"""

import base64
import csv
import html
import json
import random
import re
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from roadsign_ocr.batch import (
    JOURNAL_FILE,
    MANIFEST_FILE,
    BatchProcessor,
    ImageStatus,
    RunStatus,
    _Journal,
    _is_supported,
    _write_atomic,
    predictions_from_records,
)
from roadsign_ocr.config import AppConfig, BatchConfig, OCRConfig
from roadsign_ocr.evaluation import (
    GROUND_TRUTH_COLUMNS,
    SampleEvaluation,
    evaluate,
    load_ground_truth,
)
from roadsign_ocr.image_loader import ImageLoadError, load_image
from roadsign_ocr.ocr_engine import PaddleOCREngine
from roadsign_ocr.uploads import jpeg_preview

TEXT_BOARDS = (
    "Direction_Board_Green",
    "Direction_Board_Blue",
    "Text_Info_Board",
    "Highway_Start",
)
SPEED_LIMITS = tuple(
    f"Speed_Limit_{value}"
    for value in (20, 25, 30, 35, 40, 50, 55, 60, 65, 70, 80, 90, 100)
)
CHECK_FOR_TEXT = (
    "Stop",
    "Give_Way",
    "Go_Slow",
    "One_Way",
    "Bus_Stops",
    "Lane_Guidance",
    "Petrol_Pump_Ahead",
    "Parking",
    "No_Parking",
    "Pedestrian_Crossing_Info",
    "Telephone_Booth_Sign",
    "Regulatory_Signs",
    "Prohibitory_Other",
)
DEFAULT_CLASSES = TEXT_BOARDS + SPEED_LIMITS

LANGUAGES = {
    "english": OCRConfig(),
    # One model that reads Devanagari as well as English letters and digits.
    "hindi-marathi": OCRConfig(
        lang="hi",
        text_detection_model_name="PP-OCRv5_mobile_det",
        text_recognition_model_name="devanagari_PP-OCRv5_mobile_rec",
    ),
}
METHOD = "upscale"

# Suggestions for a person to confirm, not measured facts about a class.
OCR_SHARE = 0.5
CHECK_SHARE = 0.1
TEXT_CONFIDENCE = 0.8
EXAMPLES = 6

_SPEED_CLASS = re.compile(r"speed_limit_(\d+)", re.IGNORECASE)
_DISTANCE = re.compile(r"\d+(?:\.\d+)?\s*(?:km|कि\.?\s?मी\.?|किमी)(?![a-z])", re.IGNORECASE)
_HIGHWAY = re.compile(r"\b(?:NH|SH|MH|AH|NE)\s*-?\s*\d+[A-Z]?\b", re.IGNORECASE)


class SignError(RuntimeError):
    """The prototype could not be started."""


@dataclass(frozen=True)
class SignRow:
    image_name: str
    sign_class: str
    text: str
    confidence: float | None
    highway_numbers: str
    distances: str
    speed_check: str
    error: str | None


def check_speed(sign_class: str, text: str) -> str:
    """Compare the number in a Speed_Limit folder's name with the number read."""

    expected = _SPEED_CLASS.fullmatch(sign_class)
    if not expected:
        return ""
    numbers = {int(number) for number in re.findall(r"\d+", text)}
    if not numbers:
        return "NO NUMBER READ"
    return "MATCH" if int(expected[1]) in numbers else "DIFFERENT NUMBER"


def run_signs(
    dataset: Path,
    output: Path,
    per_class: int = 10,
    classes: Sequence[str] = DEFAULT_CLASSES,
    language: str = "hindi-marathi",
    engine: PaddleOCREngine | None = None,
) -> tuple[Path, RunStatus]:
    """Sample, read, and report. Repeating the same call resumes and re-scores."""

    if per_class < 1:
        raise SignError("Images per class must be at least one.")
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if not dataset.is_dir():
        raise SignError(f"Dataset folder does not exist: {dataset}")
    if output.is_relative_to(dataset):
        raise SignError("The output folder must be outside the dataset folder.")
    sample = _prepare_sample(dataset, output, per_class, classes)

    ocr_dir = output / "ocr"
    config = AppConfig(ocr=LANGUAGES[language])
    summary = BatchProcessor(
        BatchConfig(
            input_dir=output / "sample",
            output_dir=ocr_dir,
            preprocessing_methods=(METHOD,),
            recursive=True,
            resume=(ocr_dir / MANIFEST_FILE).exists(),
            process_duplicates=True,
        ),
        config,
        engine,
    ).run()

    journal = _Journal(ocr_dir / JOURNAL_FILE, read_only=True)
    rows = [_row(record) for record in journal.records()]
    truth_path = output / "ground_truth.csv"
    if not truth_path.exists():
        # Left blank on purpose: typing over OCR output would bias the check.
        _write_atomic(
            truth_path,
            lambda file: csv.writer(file, lineterminator="\n").writerows(
                [GROUND_TRUTH_COLUMNS, *((name, "") for name in sample["images"])]
            ),
            "utf-8-sig",
        )
    evaluation = evaluate(
        predictions_from_records(journal.records(), (METHOD,)),
        load_ground_truth(truth_path),
        config.evaluation,
    )
    scores = {item.image_name: item for item in evaluation.samples}
    _write_atomic(
        output / "sign_text.csv", lambda file: _write_csv(file, rows, scores), "utf-8-sig"
    )
    report = output / "report.html"
    page = _html(rows, scores, sample, language, output / "sample", summary.run_status)
    _write_atomic(report, lambda file: file.write(page))
    return report, summary.run_status


@dataclass
class ClassScan:
    """What OCR found in one class folder."""

    name: str
    images: int = 0
    with_text: int = 0
    failed: int = 0

    @property
    def readable(self) -> int:
        return self.images - self.failed

    @property
    def suggestion(self) -> str:
        if not self.readable:
            return "CHECK"
        share = self.with_text / self.readable
        return "OCR" if share >= OCR_SHARE else "CHECK" if share >= CHECK_SHARE else "NO OCR"


def has_text(result: dict[str, Any]) -> bool:
    """Ignore single characters, which arrows and symbols are often misread as."""

    return any(
        (region["confidence"] or 0) >= TEXT_CONFIDENCE
        and sum(character.isalnum() for character in region["text"]) >= 2
        for region in result["regions"]
    )


def mix_classes(names: list[str]) -> list[str]:
    """Take one random image per class in turn, so every class fills up together."""

    groups: dict[str, list[str]] = {}
    for name in names:
        groups.setdefault(name.split("/")[0], []).append(name)
    turns = []
    for folder, group in groups.items():
        # Random, because neighbouring video frames show the same sign.
        random.Random(f"roadsign:{folder}").shuffle(group)
        turns += [(turn, folder, name) for turn, name in enumerate(group)]
    return [name for _, _, name in sorted(turns)]


def scan_classes(
    dataset: Path,
    output: Path,
    per_class: int | None = None,
    language: str = "hindi-marathi",
    engine: PaddleOCREngine | None = None,
    workers: int = 1,
) -> tuple[Path, RunStatus]:
    """Look for text in every class folder, to find which classes need OCR.

    Reads every image, or a random ``per_class`` sample. Repeating the same call
    continues where it stopped.
    """

    if per_class is not None and per_class < 1:
        raise SignError("Images per class must be at least one.")
    dataset, output = Path(dataset).resolve(), Path(output).resolve()
    if not dataset.is_dir():
        raise SignError(f"Dataset folder does not exist: {dataset}")
    if output.is_relative_to(dataset):
        raise SignError("The output folder must be outside the dataset folder.")
    folders = sorted(
        path.name for path in dataset.iterdir() if path.is_dir() and path.name[0] != "."
    )
    if not folders:
        raise SignError(f"{dataset} has no class folders.")
    source = dataset
    if per_class is not None:
        _prepare_sample(dataset, output, per_class, folders)
        source = output / "sample"
    ocr_dir = output / "ocr"
    summary = BatchProcessor(
        BatchConfig(
            input_dir=source,
            output_dir=ocr_dir,
            preprocessing_methods=(METHOD,),
            recursive=True,
            resume=(ocr_dir / MANIFEST_FILE).exists(),
        ),
        AppConfig(ocr=LANGUAGES[language], batch_size=100),
        engine,
        order=mix_classes,
        workers=workers,
    ).run()

    journal = _Journal(ocr_dir / JOURNAL_FILE, read_only=True)
    scans = {name: ClassScan(name) for name in folders}
    found: list[tuple[str, str, str, float | None]] = []
    for record in journal.records():
        name = record["image_name"]
        folder = name.split("/")[0]
        if "/" not in name or record["status"] == ImageStatus.UNSUPPORTED.value:
            continue
        scan = scans.setdefault(folder, ClassScan(folder))
        scan.images += 1
        # An identical file is not read twice; it has the same text.
        if record["duplicate_of"]:
            record = journal.record(record["duplicate_of"])
        if record["status"] == ImageStatus.FAILED.value:
            scan.failed += 1
        elif has_text(record["results"][0]):
            scan.with_text += 1
            result = record["results"][0]
            found.append(
                (name, folder, " ".join(result["text"].split()), result["confidence"])
            )
    order = {"OCR": 0, "CHECK": 1, "NO OCR": 2}
    ranked = sorted(
        (scan for scan in scans.values()),
        key=lambda scan: (order[scan.suggestion], -scan.with_text, scan.name),
    )
    _write_atomic(
        output / "classes.csv",
        lambda file: csv.writer(file, lineterminator="\n").writerows(
            [
                ("class", "suggestion", "images_checked", "images_with_text", "failed"),
                *((s.name, s.suggestion, s.images, s.with_text, s.failed) for s in ranked),
            ]
        ),
        "utf-8-sig",
    )
    _write_atomic(
        output / "images_with_text.csv",
        lambda file: csv.writer(file, lineterminator="\n").writerows(
            [
                ("image_name", "class", "ocr_text", "confidence"),
                *(
                    (name, folder, _excel_safe(text), round(confidence or 0, 3))
                    for name, folder, text, confidence in found
                ),
            ]
        ),
        "utf-8-sig",
    )
    report = output / "report.html"
    page = _scan_html(ranked, found, source, per_class, summary.run_status)
    _write_atomic(report, lambda file: file.write(page))
    return report, summary.run_status


def _scan_html(
    scans: list[ClassScan],
    found: list[tuple[str, str, str, float | None]],
    source: Path,
    per_class: int | None,
    status: RunStatus,
) -> str:
    esc = html.escape
    counts = {
        kind: sum(scan.suggestion == kind for scan in scans)
        for kind in ("OCR", "CHECK", "NO OCR")
    }
    scope = f"a random sample of up to {per_class} images per class" if per_class else "every image"
    tiles = [
        ("Classes", len(scans)),
        ("Images checked", sum(scan.images for scan in scans)),
        ("Need OCR", counts["OCR"]),
        ("Check by eye", counts["CHECK"]),
        ("No OCR", counts["NO OCR"]),
    ]
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Classes that need OCR</title><style>{_STYLE}</style><main>"
        f'<h1>Classes that need OCR</h1><p class="muted">Based on {scope}.</p>'
    ]
    if status is not RunStatus.COMPLETED:
        parts.append(
            '<p class="bad">The scan stopped early. Classes without images checked '
            "are not decided yet. Run the same command to continue.</p>"
        )
    parts.append('<div class="tiles">')
    parts += [f'<div class="tile">{name}<b>{value}</b></div>' for name, value in tiles]
    parts.append(
        "</div><p>Need OCR: text found in at least half of the images. Check by eye: in "
        f"{CHECK_SHARE:.0%} to {OCR_SHARE:.0%}. These are suggestions. OCR can miss blurry "
        "text or read a symbol as text, so confirm them with the images.</p>"
        '<div class="wrap"><table><tr><th>Class<th>Suggestion<th>Images checked'
        "<th>With text<th>Share<th>Could not be opened</tr>"
    )
    for scan in scans:
        share = f"{scan.with_text / scan.readable:.0%}" if scan.readable else "–"
        kind = ' class="good"' if scan.suggestion == "OCR" else ""
        parts.append(
            f"<tr><td>{esc(scan.name)}<td{kind}>{scan.suggestion}<td>{scan.images}"
            f"<td>{scan.with_text}<td>{share}<td>{scan.failed}</tr>"
        )
    parts.append("</table></div><h2>Examples with text</h2>")
    for scan in scans:
        examples = [item for item in found if item[1] == scan.name]
        if not examples:
            continue
        # Spread out, because neighbouring video frames show the same sign.
        step = max(1, len(examples) // EXAMPLES)
        parts.append(
            f'<h3>{esc(scan.name)}</h3><div class="wrap"><table>'
            "<tr><th>Image<th>Text read by OCR</tr>"
        )
        parts += [
            f'<tr><td>{_thumbnail(source / name)}<td class="text">{esc(text)}</tr>'
            for name, _, text, _ in examples[::step][:EXAMPLES]
        ]
        parts.append("</table></div>")
    parts.append("</main></html>\n")
    return "".join(parts)


def _prepare_sample(
    dataset: Path, output: Path, per_class: int, classes: Sequence[str]
) -> dict[str, Any]:
    """Copy a repeatable random sample, or reuse the one already copied."""

    record = output / "sample.json"
    request = {"dataset": str(dataset), "per_class": per_class, "classes": sorted(classes)}
    if record.exists():
        saved = json.loads(record.read_text(encoding="utf-8"))
        if saved["request"] != request:
            raise SignError(
                f"{output} already holds a sample made with other settings. "
                "Choose another --output folder."
            )
        return saved
    if (output / "sample").exists():
        # No record means copying was cut short, or the folder is not ours.
        raise SignError(f"{output / 'sample'} is incomplete. Choose another --output folder.")

    folders = {path.name.casefold(): path for path in dataset.iterdir() if path.is_dir()}
    available: dict[str, int] = {}
    missing: list[str] = []
    chosen: list[tuple[str, Path]] = []
    for name in classes:
        folder = folders.get(name.casefold())
        files = (
            sorted(p for p in folder.rglob("*") if p.is_file() and _is_supported(p.name))
            if folder
            else []
        )
        if not files:
            missing.append(name)
            continue
        available[folder.name] = len(files)
        # Random, because neighbouring video frames show the same sign.
        picked = random.Random(f"roadsign:{name}").sample(files, min(per_class, len(files)))
        chosen += [
            (f"{folder.name}/{'__'.join(path.relative_to(folder).parts)}", path)
            for path in sorted(picked)
        ]
    if not chosen:
        raise SignError(
            f"No images found in {dataset}. It must contain class folders such as "
            f"{classes[0]}."
        )
    for name, source in chosen:
        target = output / "sample" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    saved = {
        "request": request,
        "available": available,
        "missing": missing,
        "images": [name for name, _ in chosen],
    }
    _write_atomic(
        record, lambda file: json.dump(saved, file, ensure_ascii=False, indent=2)
    )
    return saved


def _row(record: dict[str, Any]) -> SignRow:
    result = record["results"][0] if record["results"] else {}
    text = " ".join(result.get("text", "").split())
    sign_class = record["image_name"].split("/")[0]
    error = result.get("error") or record["error"]
    return SignRow(
        image_name=record["image_name"],
        sign_class=sign_class,
        text=text,
        confidence=result.get("confidence"),
        highway_numbers="; ".join(_HIGHWAY.findall(text)),
        distances="; ".join(_DISTANCE.findall(text)),
        speed_check="" if error else check_speed(sign_class, text),
        error=error,
    )


def _result(row: SignRow, score: SampleEvaluation | None) -> str:
    if score is None:
        return ""
    return "CORRECT" if score.exact_match else "WRONG"


def _write_csv(
    file: TextIO, rows: list[SignRow], scores: dict[str, SampleEvaluation]
) -> None:
    writer = csv.writer(file, lineterminator="\n")
    writer.writerow(
        (
            "image_name", "sign_class", "ocr_text", "highway_numbers", "distances",
            "speed_check", "confidence", "verified_text", "result", "error",
        )
    )
    for row in rows:
        score = scores.get(row.image_name)
        cells = (
            row.image_name, row.sign_class, row.text, row.highway_numbers, row.distances,
            row.speed_check, "" if row.confidence is None else round(row.confidence, 3),
            score.ground_truth_text if score else "", _result(row, score), row.error or "",
        )
        writer.writerow(_excel_safe(cell) for cell in cells)


def _excel_safe(cell: Any) -> Any:
    """Excel would run text that starts like a formula."""

    return f"'{cell}" if isinstance(cell, str) and cell[:1] in tuple("=+-@") else cell


_STYLE = """
body{font:15px/1.5 "Segoe UI","Nirmala UI",sans-serif;margin:0;background:#f4f6f9;color:#172033}
main{max-width:1120px;margin:auto;padding:32px 20px}h1{margin:0}h2{margin:32px 0 10px}
p{margin:6px 0}.muted{color:#586479}.tiles{display:flex;flex-wrap:wrap;gap:12px;margin:20px 0}
.tile{background:#fff;border:1px solid #d9dfe8;border-radius:8px;padding:14px 18px;min-width:150px;flex:1}
.tile b{display:block;font-size:26px}table{width:100%;border-collapse:collapse;background:#fff}
th,td{padding:9px 12px;border:1px solid #d9dfe8;text-align:left;vertical-align:middle}
th{background:#e9edf4}img{max-width:220px;max-height:130px;display:block}.text{font-size:17px}
.good{color:#176b36;font-weight:600}.bad{color:#b3261e;font-weight:600}.wrap{overflow-x:auto}
"""


def _html(
    rows: list[SignRow],
    scores: dict[str, SampleEvaluation],
    sample: dict[str, Any],
    language: str,
    folder: Path,
    status: RunStatus,
) -> str:
    esc = html.escape
    speed = [row for row in rows if row.speed_check]
    matched = sum(row.speed_check == "MATCH" for row in speed)
    correct = sum(score.exact_match for score in scores.values())
    tiles = [
        ("Images tested", str(len(rows))),
        ("Text found", f"{sum(bool(row.text) for row in rows)} of {len(rows)}"),
    ]
    if speed:
        tiles.append(("Speed number matches folder", f"{matched} of {len(speed)}"))
    tiles.append(
        ("Exactly correct", f"{correct} of {len(scores)}" if scores else "Not checked yet")
    )
    parts = [
        '<!doctype html><html lang="en"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        f"<title>Road sign OCR prototype</title><style>{_STYLE}</style><main>"
        "<h1>Road sign OCR prototype</h1>"
        f'<p class="muted">Random sample from {len(sample["available"])} classes. '
        f"Language: {esc(language)}.</p>"
    ]
    if status is not RunStatus.COMPLETED:
        parts.append('<p class="bad">OCR stopped early. These results are partial.</p>')
    parts.append('<div class="tiles">')
    parts += [f'<div class="tile">{name}<b>{value}</b></div>' for name, value in tiles]
    parts.append("</div>")
    parts.append(
        f"<p>Accuracy is based on {len(scores)} images whose text a person typed in. "
        "A result counts as correct only if the whole text matches, ignoring capital letters.</p>"
        if scores
        else "<p>Accuracy is not known yet. It appears after the correct text is typed in "
        "ground_truth.csv.</p>"
    )
    parts.append(
        '<h2>Results by class</h2><div class="wrap"><table><tr><th>Class<th>Images in dataset'
        "<th>Tested<th>Text found<th>Speed matches folder<th>Exactly correct</tr>"
    )
    for name, total in sample["available"].items():
        group = [row for row in rows if row.sign_class == name]
        checked = [scores[r.image_name] for r in group if r.image_name in scores]
        limits = [row for row in group if row.speed_check]
        parts.append(
            f"<tr><td>{esc(name)}<td>{total}<td>{len(group)}"
            f"<td>{sum(bool(row.text) for row in group)}<td>"
            + (f"{sum(r.speed_check == 'MATCH' for r in limits)} of {len(limits)}" if limits else "–")
            + "<td>"
            + (f"{sum(s.exact_match for s in checked)} of {len(checked)}" if checked else "–")
            + "</tr>"
        )
    parts.append("</table></div>")
    if sample["missing"]:
        parts.append(f"<p>No images found for: {esc(', '.join(sample['missing']))}.</p>")
    parts.append(
        '<h2>Every image</h2><div class="wrap"><table>'
        "<tr><th>Image<th>Class<th>Text read by OCR<th>Check</tr>"
    )
    for row in rows:
        score = scores.get(row.image_name)
        notes = []
        if row.error:
            notes.append(f'<span class="bad">Failed: {esc(row.error)}</span>')
        if row.speed_check:
            kind = "good" if row.speed_check == "MATCH" else "bad"
            notes.append(f'<span class="{kind}">Speed: {row.speed_check.lower()}</span>')
        if score:
            kind = "good" if score.exact_match else "bad"
            notes.append(f'<span class="{kind}">{_result(row, score).capitalize()}</span>')
            if not score.exact_match:
                notes.append(f"Correct text: {esc(score.ground_truth_text)}")
        confidence = "" if row.confidence is None else f"OCR confidence {row.confidence:.0%}"
        parts.append(
            f"<tr><td>{_thumbnail(folder / row.image_name)}<td>{esc(row.sign_class)}"
            f'<td><div class="text">{esc(row.text) or "No text found"}</div>'
            f'<span class="muted">{confidence}</span><td>{"<br>".join(notes) or "–"}</tr>'
        )
    parts.append(
        '</table></div><p class="muted">Confidence is the OCR engine\'s own score. '
        "It is not accuracy.</p></main></html>\n"
    )
    return "".join(parts)


def _thumbnail(path: Path) -> str:
    try:
        content = jpeg_preview(load_image(path), 440)
    except (ImageLoadError, ValueError, OSError):
        return "Image cannot be shown"
    data = base64.b64encode(content).decode("ascii")
    return f'<img alt="{html.escape(path.name)}" src="data:image/jpeg;base64,{data}">'
