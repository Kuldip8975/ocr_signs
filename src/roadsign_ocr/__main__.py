"""Command line entry point: ``python -m roadsign_ocr --help``."""

import argparse
import logging
import signal
import sys
from collections.abc import Sequence
from pathlib import Path

from roadsign_ocr.batch import (
    BatchError,
    BatchProcessor,
    ImageStatus,
    RunStatus,
    default_workers,
)
from roadsign_ocr.config import AppConfig, BatchConfig, ReportConfig
from roadsign_ocr.evaluation import EvaluationError
from roadsign_ocr.preprocessing import PreprocessingMethod
from roadsign_ocr.reporting import ReportError, generate_report
from roadsign_ocr.signs import DEFAULT_CLASSES, LANGUAGES, SignError, run_signs, scan_classes

EXIT_OK = 0
EXIT_IMAGES_FAILED = 1
EXIT_ERROR = 2
EXIT_INTERRUPTED = 130


def build_parser() -> argparse.ArgumentParser:
    defaults = AppConfig()
    parser = argparse.ArgumentParser(prog="python -m roadsign_ocr")
    commands = parser.add_subparsers(dest="command", required=True)
    batch = commands.add_parser(
        "batch",
        help="run OCR on every image in a folder",
        description="Run OCR on every image in a folder. Originals are never changed.",
        epilog="Exit codes: 0 all images done, 1 some images failed, "
        "2 the run could not start or finish, 130 interrupted.",
    )
    batch.add_argument("--input", type=Path, required=True, help="folder of images")
    batch.add_argument(
        "--output",
        type=Path,
        default=defaults.output_dir / "batch",
        help="results folder (default: %(default)s)",
    )
    batch.add_argument(
        "--methods",
        nargs="+",
        default=[PreprocessingMethod.ORIGINAL.value],
        choices=[method.value for method in PreprocessingMethod],
        metavar="METHOD",
        help="preprocessing methods to run on each image: %(choices)s "
        "(default: original)",
    )
    batch.add_argument(
        "--batch-size",
        type=int,
        default=defaults.batch_size,
        help="images between status-file updates (default: %(default)s)",
    )
    batch.add_argument(
        "--recursive", action="store_true", help="include images in subfolders"
    )
    existing = batch.add_mutually_exclusive_group()
    existing.add_argument(
        "--resume", action="store_true", help="continue the run in the output folder"
    )
    existing.add_argument(
        "--overwrite",
        action="store_true",
        help="delete the previous run's results in the output folder and start again",
    )
    batch.add_argument(
        "--process-duplicates",
        action="store_true",
        help="run OCR on identical files instead of only recording them",
    )
    batch.add_argument(
        "--ground-truth",
        type=Path,
        help="manually verified CSV; adds an evaluation report when the run completes",
    )

    report = commands.add_parser(
        "report",
        help="create charts and reports from batch results",
        description="Create charts and reports from batch results. OCR is not run again.",
        epilog="Exit codes: 0 report written, 2 the report could not be written.",
    )
    report.add_argument(
        "--batch",
        type=Path,
        default=defaults.output_dir / "batch",
        help="batch results folder (default: %(default)s)",
    )
    report.add_argument(
        "--output",
        type=Path,
        help="report folder (default: outputs/reports/ plus the batch folder's name)",
    )
    report.add_argument(
        "--ground-truth",
        type=Path,
        help="manually verified CSV; without it, no accuracy is calculated",
    )
    report.add_argument(
        "--overwrite",
        action="store_true",
        help="replace the previous report in the output folder",
    )
    report.add_argument(
        "--max-images",
        type=int,
        default=ReportConfig.max_images,
        help="most images to annotate, 0 for none (default: %(default)s)",
    )
    report.add_argument(
        "--review-below",
        type=float,
        default=ReportConfig.review_confidence_below,
        help="list images for review below this confidence (default: %(default)s)",
    )

    signs = commands.add_parser(
        "signs",
        help="try OCR on a sample from a dataset of sign-class folders",
        description="Copy a random sample from class folders such as Speed_Limit_50, "
        "read it, and write report.html, sign_text.csv, and a ground_truth.csv to fill "
        "in. Run the same command again to continue or to add accuracy.",
    )
    signs.add_argument(
        "--dataset", type=Path, required=True, help="folder that holds the class folders"
    )
    signs.add_argument(
        "--output",
        type=Path,
        default=defaults.output_dir / "signs",
        help="results folder (default: %(default)s)",
    )
    signs.add_argument(
        "--per-class", type=int, default=10, help="images per class (default: %(default)s)"
    )
    signs.add_argument(
        "--classes",
        nargs="+",
        default=list(DEFAULT_CLASSES),
        metavar="CLASS",
        help="class folders to read (default: text boards and speed limits)",
    )
    signs.add_argument(
        "--language",
        choices=list(LANGUAGES),
        default="hindi-marathi",
        help="hindi-marathi also reads English (default: %(default)s)",
    )

    scan = commands.add_parser(
        "scan",
        help="find which sign-class folders contain text",
        description="Look for text in every class folder and suggest which classes need "
        "OCR. Images are only read. Run the same command again to continue.",
    )
    scan.add_argument(
        "--dataset", type=Path, required=True, help="folder that holds the class folders"
    )
    scan.add_argument(
        "--output",
        type=Path,
        default=defaults.output_dir / "signs_scan",
        help="results folder (default: %(default)s)",
    )
    scan.add_argument(
        "--per-class", type=int, help="random images per class (default: every image)"
    )
    scan.add_argument(
        "--workers", type=int, help="OCR processes (default: based on this computer)"
    )
    scan.add_argument("--language", choices=list(LANGUAGES), default="hindi-marathi")
    return parser


def main(arguments: Sequence[str] | None = None) -> int:
    options = build_parser().parse_args(arguments)
    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    package_logger = logging.getLogger("roadsign_ocr")
    package_logger.addHandler(console)
    package_logger.setLevel(logging.INFO)
    package_logger.propagate = False
    try:
        if options.command == "report":
            return _report(options)
        if options.command == "signs":
            return _signs(options)
        if options.command == "scan":
            return _scan(options)
        return _batch(options)
    except (BatchError, ReportError, SignError, EvaluationError, ValueError, OSError) as error:
        package_logger.error("%s", error)
        return EXIT_ERROR
    except KeyboardInterrupt:
        package_logger.warning("Interrupted before output could be finalized.")
        return EXIT_INTERRUPTED
    finally:
        package_logger.removeHandler(console)
        package_logger.propagate = True


def _report(options: argparse.Namespace) -> int:
    path = generate_report(
        ReportConfig(
            batch_dir=options.batch,
            output_dir=options.output
            or AppConfig().reports_dir / options.batch.resolve().name,
            ground_truth_path=options.ground_truth,
            overwrite=options.overwrite,
            max_images=options.max_images,
            review_confidence_below=options.review_below,
        )
    )
    print(f"Report: {path}")
    return EXIT_OK


def _signs(options: argparse.Namespace) -> int:
    report, status = run_signs(
        options.dataset,
        options.output,
        options.per_class,
        options.classes,
        options.language,
    )
    print(f"Report: {report}")
    print(f"Type the correct text in: {report.with_name('ground_truth.csv')}")
    return EXIT_INTERRUPTED if status is RunStatus.INTERRUPTED else EXIT_OK


def _scan(options: argparse.Namespace) -> int:
    report, status = scan_classes(
        options.dataset,
        options.output,
        options.per_class,
        options.language,
        workers=options.workers or default_workers(),
    )
    print(f"Report: {report}")
    return EXIT_INTERRUPTED if status is RunStatus.INTERRUPTED else EXIT_OK


def _batch(options: argparse.Namespace) -> int:
    # Treat a normal stop request like Ctrl+C so finished results are saved.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)
    summary = BatchProcessor(
        BatchConfig(
            input_dir=options.input,
            output_dir=options.output,
            preprocessing_methods=tuple(options.methods),
            recursive=options.recursive,
            resume=options.resume,
            overwrite=options.overwrite,
            process_duplicates=options.process_duplicates,
            ground_truth_path=options.ground_truth,
        ),
        AppConfig(batch_size=options.batch_size),
    ).run()
    print(f"Results: {summary.output_dir}")
    print(f"Evaluation: {summary.evaluation}")
    if summary.run_status is RunStatus.INTERRUPTED:
        return EXIT_INTERRUPTED
    if summary.status_counts[ImageStatus.FAILED.value]:
        return EXIT_IMAGES_FAILED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
