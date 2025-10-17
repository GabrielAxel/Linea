"""Inject controlled noise into synthetic PDFs for OCR robustness tests.

For each case folder, the script reads clean documents (W-2, paystub, bank
statement) and emits *_noisy.pdf variants preferred by downstream intake/OCR
pipelines when present.

Example:
    python3 scripts/inject_noise.py --root data/synth --cohorts A --skew 2.0 --dpi 150 --jpeg 70
"""
from __future__ import annotations

import random
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import fitz  # PyMuPDF
import numpy as np
import typer
from loguru import logger

app = typer.Typer(add_completion=False, no_args_is_help=True)

PDF_BASENAMES = ["w2_2024.pdf", "paystub_may.pdf", "bank_apr_may.pdf"]
DEFAULT_SEED = 12345


def configure_logging() -> None:
    """Configure structured logging."""
    logger.remove()
    logger.add(sys.stderr, format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}", level="INFO")


def _list_case_pdfs(case_dir: Path) -> List[Path]:
    """Return expected PDF paths for a case directory."""
    return [case_dir / name for name in PDF_BASENAMES]


def _rasterize_pdf_to_images(pdf_path: Path, dpi: int) -> List[np.ndarray]:
    """Rasterize a PDF into BGR numpy images at the specified DPI."""
    images: List[np.ndarray] = []
    with fitz.open(pdf_path) as doc:
        for page in doc:
            pix = page.get_pixmap(dpi=dpi, alpha=False)
            arr = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
            if pix.n == 1:
                arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
            elif pix.n == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            else:
                # Convert RGBA to BGR
                arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGR)
            images.append(arr)
    return images


def _transform_image(
    img: np.ndarray,
    skew: float,
    jpeg_quality: int,
    rng: random.Random,
) -> Tuple[bytes, int, int]:
    """Rotate, blur (if enabled), and recompress an image into JPEG bytes."""
    height, width = img.shape[:2]
    angle = rng.uniform(-skew, skew) if skew > 0 else 0.0
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), angle, 1.0)
    rotated = cv2.warpAffine(
        img,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255),
    )

    if skew > 0:
        rotated = cv2.GaussianBlur(rotated, (3, 3), 0)

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)]
    success, buffer = cv2.imencode(".jpg", rotated, encode_params)
    if not success:
        raise RuntimeError("JPEG encoding failed.")
    return buffer.tobytes(), width, height


def _images_to_pdf(
    payloads: Sequence[Tuple[bytes, int, int]],
    out_path: Path,
    dpi: int,
) -> None:
    """Create a PDF from JPEG bytes preserving approximate physical size."""
    doc = fitz.open()
    for image_bytes, width_px, height_px in payloads:
        width_points = width_px / dpi * 72
        height_points = height_px / dpi * 72
        rect = fitz.Rect(0, 0, width_points, height_points)
        page = doc.new_page(width=rect.width, height=rect.height)
        page.insert_image(rect, stream=image_bytes)
    doc.save(out_path)
    doc.close()


def _noisy_target(pdf_path: Path) -> Path:
    """Return the output path for the noisy variant of pdf_path."""
    return pdf_path.with_name(f"{pdf_path.stem}_noisy.pdf")


def _process_pdf(
    pdf_path: Path,
    skew: float,
    dpi: int,
    jpeg_quality: int,
    overwrite: bool,
    rng: random.Random,
) -> bool:
    """Create a noisy variant of the given PDF; return True if written."""
    if not pdf_path.exists():
        logger.warning("Source PDF missing: {path}", path=pdf_path)
        return False

    noisy_path = _noisy_target(pdf_path)
    if noisy_path.exists() and not overwrite:
        logger.info("Skipping existing noisy PDF (use --overwrite): {path}", path=noisy_path)
        return False

    try:
        images = _rasterize_pdf_to_images(pdf_path, dpi=dpi)
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.warning("Rasterization failed for {path}: {error}", path=pdf_path, error=exc)
        return False

    if not images:
        logger.warning("No pages rendered for {path}", path=pdf_path)
        return False

    payloads: List[Tuple[bytes, int, int]] = []
    try:
        local_seed = rng.randint(0, 2_147_483_647)
        local_rng = random.Random(local_seed)
        for img in images:
            payloads.append(_transform_image(img, skew=skew, jpeg_quality=jpeg_quality, rng=local_rng))
    except Exception as exc:  # pragma: no cover
        logger.warning("Transform failed for {path}: {error}", path=pdf_path, error=exc)
        return False

    try:
        _images_to_pdf(payloads, noisy_path, dpi=dpi)
    except Exception as exc:  # pragma: no cover
        logger.warning("Failed to write noisy PDF {path}: {error}", path=noisy_path, error=exc)
        return False

    return True


def _process_case(
    case_dir: Path,
    skew: float,
    dpi: int,
    jpeg_quality: int,
    overwrite: bool,
    rng: random.Random,
) -> Counter:
    """Process all PDFs in a case directory."""
    counts: Counter = Counter()
    for pdf_path in _list_case_pdfs(case_dir):
        written = _process_pdf(pdf_path, skew=skew, dpi=dpi, jpeg_quality=jpeg_quality, overwrite=overwrite, rng=rng)
        if written:
            counts["files_created"] += 1
        else:
            counts["files_skipped"] += 1
    return counts


def _parse_cohorts(root: Path, cohort_str: Optional[str]) -> List[str]:
    """Resolve cohort directories from CLI input or filesystem."""
    if cohort_str:
        cohorts = [token.strip() for token in cohort_str.split(",") if token.strip()]
    else:
        if not root.exists():
            raise FileNotFoundError(f"Root directory {root} not found.")
        cohorts = sorted([path.name for path in root.iterdir() if path.is_dir()])
    return cohorts


@app.command()
def main(
    root: Path = typer.Option(
        ...,
        "--root",
        exists=True,
        file_okay=False,
        dir_okay=True,
        help="Root directory containing cohort folders.",
    ),
    cohorts: Optional[str] = typer.Option(
        None, "--cohorts", help="Comma-separated list of cohort folders to process."
    ),
    skew: float = typer.Option(1.5, "--skew", help="Max absolute rotation (degrees)."),
    dpi: int = typer.Option(150, "--dpi", help="Rasterization DPI for intermediate images."),
    jpeg: int = typer.Option(72, "--jpeg", help="JPEG quality (50-95)."),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Overwrite existing *_noisy.pdf files."
    ),
) -> None:
    """Generate noisy PDF variants to simulate scan artifacts for OCR."""
    configure_logging()

    skew = max(0.0, min(skew, 10.0))
    if not (50 <= jpeg <= 95):
        raise typer.BadParameter("JPEG quality must be between 50 and 95.", param_hint="--jpeg")
    if dpi <= 0:
        raise typer.BadParameter("DPI must be positive.", param_hint="--dpi")

    try:
        cohort_list = _parse_cohorts(root, cohorts)
    except FileNotFoundError as exc:
        logger.error(str(exc))
        raise typer.Exit(code=1) from exc

    if not cohort_list:
        logger.error("No cohort folders found under {root}", root=root)
        raise typer.Exit(code=1)

    rng = random.Random(DEFAULT_SEED)
    overall: Counter = Counter()
    for cohort in cohort_list:
        cohort_dir = root / cohort
        if not cohort_dir.exists():
            logger.warning("Cohort directory missing: {dir}", dir=cohort_dir)
            continue

        cohort_counts: Counter = Counter()
        for case_dir in sorted(cohort_dir.iterdir()):
            if not case_dir.is_dir() or not case_dir.name.startswith("CASE"):
                continue
            cohort_counts += _process_case(
                case_dir,
                skew=skew,
                dpi=dpi,
                jpeg_quality=jpeg,
                overwrite=overwrite,
                rng=rng,
            )

        overall += cohort_counts
        logger.info(
            "Cohort {cohort}: files_created={created} files_skipped={skipped}",
            cohort=cohort,
            created=cohort_counts.get("files_created", 0),
            skipped=cohort_counts.get("files_skipped", 0),
        )

    logger.info(
        "Noise injection complete: files_created={created} files_skipped={skipped}",
        created=overall.get("files_created", 0),
        skipped=overall.get("files_skipped", 0),
    )


if __name__ == "__main__":
    app()
