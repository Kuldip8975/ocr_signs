"""Matplotlib charts and annotated images. Nothing here calculates a metric."""

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import matplotlib
import numpy as np
from matplotlib import font_manager, patheffects
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from matplotlib.patches import Polygon
from matplotlib.ticker import MaxNLocator

from roadsign_ocr.evaluation import ConfidenceDistribution

_SURFACE = "#ffffff"
_INK = "#191919"
_MUTED = "#666666"
_GRID = "#e7e7e7"
_BASELINE = "#c2c2c2"
_BLUE = "#257de0"
_BLUE_WASH = "#cce3fd"
_ORANGE = "#f47230"

_CHART_DPI = 150
_IMAGE_DPI = 100
_MAX_PANEL_PIXELS = 1200
_ROW_INCHES = 0.42
_MAX_LISTED_REGIONS = 15


@dataclass(frozen=True)
class MetricPanel:
    """One column of horizontal bars; ``None`` values are labelled ``n/a``.

    Give panels the same ``maximum`` so that equal bars mean equal values.
    """

    title: str
    values: Sequence[float | None]
    format_value: Callable[[float], str]
    maximum: float | None = None
    comparison: Sequence[float | None] | None = None


@dataclass(frozen=True)
class ImagePanel:
    """A display-sized BGR image with text regions scaled to match it."""

    method: str
    image: np.ndarray | None
    regions: Sequence[Mapping[str, Any]]
    caption: str


def save_bar_panels(
    path: Path,
    title: str,
    note: str,
    labels: Sequence[str],
    panels: Sequence[MetricPanel],
    legend: tuple[str, str] | None = None,
) -> None:
    """Draw side-by-side bar panels that share their row labels."""

    grouped = legend is not None
    rows = len(labels)
    with _style():
        figure = Figure(
            figsize=(
                max(6.5, 2.2 + 2.6 * len(panels)),
                1.5 + rows * _ROW_INCHES * (1.5 if grouped else 1),
            ),
            layout="constrained",
        )
        axes = figure.subplots(1, len(panels), sharey=True, squeeze=False)[0]
        positions = np.arange(rows)
        for axis, panel in zip(axes, panels):
            series = [(panel.values, _BLUE, 0.0, 0.48)]
            if panel.comparison is not None:
                series = [
                    (panel.values, _BLUE, -0.17, 0.3),
                    (panel.comparison, _ORANGE, 0.17, 0.3),
                ]
            known = [v for values, *_ in series for v in values if v is not None]
            limit = panel.maximum or max(known, default=0) or 1
            for values, color, offset, height in series:
                axis.barh(
                    positions + offset,
                    [value or 0 for value in values],
                    height=height,
                    color=color,
                )
                for position, value in zip(positions, values):
                    axis.text(
                        (value or 0) + limit * 0.02,
                        position + offset,
                        "n/a" if value is None else panel.format_value(value),
                        va="center",
                        color=_INK if value is not None else _MUTED,
                        fontsize=9,
                    )
            # Every bar carries its value, so the value axis would be repetition.
            axis.set_xlim(0, limit * 1.3)
            axis.set_xticks([])
            axis.set_title(panel.title, loc="left", fontsize=10, color=_INK)
            axis.spines[["top", "right", "bottom"]].set_visible(False)
            axis.tick_params(length=0)
        axes[0].set_yticks(positions, labels, parse_math=False)
        axes[0].set_ylim(rows - 0.5, -0.5)
        if legend is not None:
            figure.legend(
                [matplotlib.patches.Patch(color=c) for c in (_BLUE, _ORANGE)],
                legend,
                loc="outside upper right",
                ncols=2,
                frameon=False,
                labelcolor=_MUTED,
            )
        _finish(figure, path, title, note)


def save_confidence_histograms(
    path: Path, title: str, note: str, distributions: Sequence[ConfidenceDistribution]
) -> None:
    """Draw one histogram per method on shared axes."""

    with _style():
        figure = Figure(
            figsize=(7, 1.2 + 1.5 * len(distributions)), layout="constrained"
        )
        axes = figure.subplots(
            len(distributions), 1, sharex=True, sharey=True, squeeze=False
        )[:, 0]
        for axis, item in zip(axes, distributions):
            edges = np.asarray(item.bin_edges)
            axis.bar(
                edges[:-1],
                item.bin_counts,
                width=np.diff(edges),
                align="edge",
                color=_BLUE,
                edgecolor=_SURFACE,
                linewidth=2,
            )
            axis.set_title(
                f"{item.preprocessing_method} ({item.count} images)",
                loc="left",
                fontsize=10,
                color=_INK,
            )
            axis.set_xlim(0, 1)
            axis.set_xticks(edges)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
            axis.set_ylim(bottom=0, top=max(1, *item.bin_counts, axis.get_ylim()[1]))
            axis.set_ylabel("Images")
            _recessive_grid(axis, "y")
        axes[-1].set_xlabel("Confidence reported by the OCR engine")
        _finish(figure, path, title, note)


def save_time_distribution(
    path: Path, title: str, note: str, seconds_by_method: Mapping[str, Sequence[float]]
) -> None:
    """Draw a horizontal box plot per method, with whiskers at the extremes."""

    with _style():
        figure = Figure(
            figsize=(7, 1.5 + _ROW_INCHES * len(seconds_by_method)),
            layout="constrained",
        )
        axis = figure.subplots()
        axis.boxplot(
            list(seconds_by_method.values()),
            orientation="horizontal",
            whis=(0, 100),
            widths=0.45,
            patch_artist=True,
            boxprops={"facecolor": _BLUE_WASH, "edgecolor": _BLUE},
            whiskerprops={"color": _BLUE, "linewidth": 2},
            capprops={"color": _BLUE, "linewidth": 2},
            medianprops={"color": _INK, "linewidth": 2},
        )
        axis.set_yticks(range(1, len(seconds_by_method) + 1), list(seconds_by_method))
        axis.invert_yaxis()
        axis.set_xlim(left=0)
        axis.set_xlabel("OCR seconds per image")
        axis.tick_params(length=0)
        _recessive_grid(axis, "x")
        _finish(figure, path, title, note)


def make_image_panel(
    method: str, image: np.ndarray, regions: Sequence[Mapping[str, Any]], caption: str
) -> ImagePanel:
    """Shrink a processed image for display and scale its boxes by the same amount."""

    height, width = image.shape[:2]
    scale = min(1.0, _MAX_PANEL_PIXELS / max(height, width))
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    scaled = [
        {
            **region,
            "bounding_box": [[x * scale, y * scale] for x, y in region["bounding_box"]]
            if region["bounding_box"]
            else None,
        }
        for region in regions
    ]
    return ImagePanel(method, image, scaled, caption)


def save_annotated_image(path: Path, name: str, quality: str, panel: ImagePanel) -> None:
    """Draw numbered text boxes, and list the text and confidence underneath."""

    assert panel.image is not None
    height, width = panel.image.shape[:2]
    lines = [
        f"{number}.  {_shorten(region['text'] or '(no text)', 70)}"
        f"   (confidence {_confidence(region['confidence'])})"
        for number, region in enumerate(panel.regions[:_MAX_LISTED_REGIONS], start=1)
    ]
    if len(panel.regions) > _MAX_LISTED_REGIONS:
        lines.append(f"and {len(panel.regions) - _MAX_LISTED_REGIONS} more")
    if not lines:
        lines = ["No text found"]

    margin, header = 0.2, 0.75
    footer = 0.25 + 0.22 * len(lines)
    image_width = max(6.0, width / _IMAGE_DPI)
    image_height = image_width * height / width
    if image_height > 12:
        image_height = 12.0
    total_width = image_width + 2 * margin
    total_height = image_height + header + footer
    with _style():
        figure = Figure(figsize=(total_width, total_height))
        axis = figure.add_axes(
            (
                margin / total_width,
                footer / total_height,
                image_width / total_width,
                image_height / total_height,
            )
        )
        _draw_panel(axis, panel)
        left = margin / total_width
        _figure_text(figure, left, 1 - 0.28 / total_height, _shorten(name, 70), _INK, 12)
        _figure_text(
            figure,
            left,
            1 - 0.55 / total_height,
            f"Method: {panel.method}   Image quality: {quality}",
            _MUTED,
            9,
        )
        for index, line in enumerate(lines):
            _figure_text(
                figure, left, (footer - 0.22 * (index + 1)) / total_height, line, _INK, 9
            )
        _save(figure, path, _IMAGE_DPI)


def save_comparison(path: Path, name: str, panels: Sequence[ImagePanel]) -> None:
    """Draw the original beside each processed version, with the text OCR read."""

    columns = min(3, len(panels))
    rows = -(-len(panels) // columns)
    ratios = [p.image.shape[0] / p.image.shape[1] for p in panels if p.image is not None]
    panel_height = min(5.0, max(1.2, 4.2 * max(ratios, default=0.6)))
    with _style():
        figure = Figure(
            figsize=(4.2 * columns, 0.7 + rows * (panel_height + 0.75)),
            layout="constrained",
        )
        axes = figure.subplots(rows, columns, squeeze=False).ravel()
        for axis in axes[len(panels) :]:
            axis.set_axis_off()
        for axis, panel in zip(axes, panels):
            _draw_panel(axis, panel)
            axis.set_title(panel.method, loc="left", fontsize=10, color=_INK)
            axis.set_xlabel(
                _shorten(panel.caption, 48), loc="left", color=_INK, parse_math=False
            )
        _finish(figure, path, _shorten(name, 60), "", _IMAGE_DPI)


def _draw_panel(axis: Axes, panel: ImagePanel) -> None:
    axis.set_xticks([])
    axis.set_yticks([])
    if panel.image is None:
        axis.set_facecolor(_GRID)
        return
    height, width = panel.image.shape[:2]
    axis.imshow(cv2.cvtColor(panel.image, cv2.COLOR_BGR2RGB), interpolation="antialiased")
    for number, region in enumerate(panel.regions, start=1):
        box = region["bounding_box"]
        if not box:
            continue
        # The white casing keeps boxes visible on any sign color.
        axis.add_patch(
            Polygon(
                box,
                closed=True,
                fill=False,
                edgecolor=_BLUE,
                linewidth=2,
                path_effects=[
                    patheffects.Stroke(linewidth=4, foreground=_SURFACE),
                    patheffects.Normal(),
                ],
            )
        )
        axis.text(
            *box[0],
            str(number),
            color=_SURFACE,
            fontsize=8,
            ha="center",
            va="center",
            bbox={"boxstyle": "round,pad=0.25", "facecolor": _BLUE, "edgecolor": _SURFACE},
        )
    axis.set_xlim(-0.5, width - 0.5)
    axis.set_ylim(height - 0.5, -0.5)


def _style() -> Any:
    return matplotlib.rc_context(
        {
            **matplotlib.rcParamsDefault,
            "font.family": _font_families(),
            "font.size": 9,
            "figure.facecolor": _SURFACE,
            "axes.facecolor": _SURFACE,
            "axes.edgecolor": _BASELINE,
            "axes.labelcolor": _MUTED,
            "xtick.color": _MUTED,
            "ytick.color": _MUTED,
        }
    )


@lru_cache(maxsize=1)
def _font_families() -> list[str]:
    """Matplotlib's own font, then any installed font covering other scripts."""

    # Avoids a console warning for each character that no installed font covers.
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
    installed = set(font_manager.get_font_names())
    extra = ("Microsoft YaHei", "Nirmala UI", "Noto Sans CJK SC", "Noto Sans Devanagari")
    return ["DejaVu Sans", *(name for name in extra if name in installed)]


def _recessive_grid(axis: Axes, direction: str) -> None:
    axis.grid(axis=direction, color=_GRID, linewidth=0.8)
    axis.set_axisbelow(True)
    axis.spines[["top", "right", "left"]].set_visible(False)
    axis.tick_params(length=0)


def _finish(
    figure: Figure, path: Path, title: str, note: str, dpi: int = _CHART_DPI
) -> None:
    figure.suptitle(
        title, x=0.01, ha="left", fontsize=12, color=_INK, parse_math=False
    )
    if note:
        figure.supxlabel(note, x=0.01, ha="left", fontsize=8, color=_MUTED)
    _save(figure, path, dpi)


def _save(figure: Figure, path: Path, dpi: int) -> None:
    # Without the version stamp, the same data gives the same file.
    figure.savefig(path, format="png", dpi=dpi, metadata={"Software": None})


def _figure_text(
    figure: Figure, x: float, y: float, text: str, color: str, size: int
) -> None:
    # OCR text can contain "$", which Matplotlib would otherwise treat as a formula.
    figure.text(x, y, text, color=color, fontsize=size, parse_math=False)


def _shorten(text: str, length: int) -> str:
    text = " ".join(text.split())
    return text if len(text) <= length else text[: length - 3] + "..."


def _confidence(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f}"
