"""Calculate PSNR and SSIM between reference and predicted images.

The script pairs images by filename stem. Prediction suffixes such as
``_denoised`` are ignored, so ``image_01.tif`` is paired with
``image_01_denoised.tif``.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np
from skimage.metrics import peak_signal_noise_ratio
from skimage.metrics import structural_similarity


SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".png", ".jpg", ".jpeg", ".bmp"}
PREDICTION_SUFFIXES = ("_denoised", "_predicted", "_prediction")


def read_grayscale_image(path: Path) -> np.ndarray:
    """Load an image as grayscale while preserving its numeric depth."""
    image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Unable to read image: {path}")

    if image.ndim == 3:
        if image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2GRAY)
        else:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if image.ndim != 2:
        raise ValueError(
            f"Unsupported image shape for {path.name}: {image.shape}. "
            "A 2-D grayscale image is required."
        )

    return image


def _to_float_image(image: np.ndarray) -> np.ndarray:
    """Convert an image to float32, normalizing integer images to [0, 1]."""
    if np.issubdtype(image.dtype, np.integer):
        limits = np.iinfo(image.dtype)
        scale = float(limits.max - limits.min)
        if scale <= 0:
            raise ValueError(f"Invalid integer image dtype: {image.dtype}")
        return (image.astype(np.float32) - float(limits.min)) / scale

    image = image.astype(np.float32, copy=False)
    if not np.all(np.isfinite(image)):
        raise ValueError("The image contains NaN or infinite values.")
    return image


def calculate_metrics(img1: np.ndarray, img2: np.ndarray) -> tuple[float, float]:
    """Calculate PSNR in dB and SSIM for two images of identical shape."""
    if img1.shape != img2.shape:
        raise ValueError(f"Image shapes differ: {img1.shape} and {img2.shape}")

    reference = _to_float_image(img1)
    prediction = _to_float_image(img2)

    combined_min = float(min(reference.min(), prediction.min()))
    combined_max = float(max(reference.max(), prediction.max()))

    # Integer images are normalized to [0, 1]. The same fixed range is also
    # appropriate for floating-point model outputs already in that interval.
    if combined_min >= 0.0 and combined_max <= 1.0:
        data_range = 1.0
    else:
        data_range = combined_max - combined_min
        if data_range <= 0.0:
            data_range = 1.0

    smallest_dimension = min(reference.shape)
    if smallest_dimension < 3:
        raise ValueError(
            "SSIM requires images with both dimensions greater than or equal to 3."
        )

    # skimage uses a 7 x 7 window by default. Select a smaller valid odd
    # window for unusually small images.
    win_size = None
    if smallest_dimension < 7:
        win_size = (
            smallest_dimension if smallest_dimension % 2 else smallest_dimension - 1
        )

    psnr_value = peak_signal_noise_ratio(
        reference,
        prediction,
        data_range=data_range,
    )
    ssim_value = structural_similarity(
        reference,
        prediction,
        data_range=data_range,
        win_size=win_size,
    )

    return float(psnr_value), float(ssim_value)


def _canonical_stem(path: Path) -> str:
    """Return a normalized stem used to pair reference and prediction files."""
    stem = path.stem.casefold()
    changed = True
    while changed:
        changed = False
        for suffix in PREDICTION_SUFFIXES:
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                changed = True
                break
    return stem


def _list_images(folder: Path) -> list[Path]:
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder}")
    if not folder.is_dir():
        raise NotADirectoryError(f"Path is not a folder: {folder}")

    return sorted(
        (
            path
            for path in folder.iterdir()
            if path.is_file() and path.suffix.casefold() in SUPPORTED_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )


def _index_images(paths: Iterable[Path], label: str) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for path in paths:
        key = _canonical_stem(path)
        if key in index:
            raise ValueError(
                f"Ambiguous {label} filenames: {index[key].name!r} and "
                f"{path.name!r} have the same normalized name {key!r}."
            )
        index[key] = path
    return index


def _pair_images(
    original_folder: Path,
    predicted_folder: Path,
) -> tuple[list[tuple[str, Path, Path]], list[str], list[str]]:
    originals = _index_images(_list_images(original_folder), "reference")
    predictions = _index_images(_list_images(predicted_folder), "prediction")

    common_keys = sorted(originals.keys() & predictions.keys())
    pairs = [(key, originals[key], predictions[key]) for key in common_keys]
    missing_predictions = sorted(originals.keys() - predictions.keys())
    unmatched_predictions = sorted(predictions.keys() - originals.keys())
    return pairs, missing_predictions, unmatched_predictions


def compare_images(
    original_images_folder: Path,
    predicted_images_folder: Path,
    limit: int | None = None,
    csv_path: Path | None = None,
) -> tuple[float, float]:
    """Compare all matching image pairs and optionally write detailed CSV data."""
    pairs, missing_predictions, unmatched_predictions = _pair_images(
        original_images_folder,
        predicted_images_folder,
    )

    if missing_predictions:
        print(
            "Warning: no prediction found for: " + ", ".join(missing_predictions),
            file=sys.stderr,
        )
    if unmatched_predictions:
        print(
            "Warning: predictions without a reference image: "
            + ", ".join(unmatched_predictions),
            file=sys.stderr,
        )

    if limit is not None:
        if limit <= 0:
            raise ValueError("--limit must be a positive integer.")
        pairs = pairs[:limit]

    if not pairs:
        raise ValueError(
            "No matching image pair was found. Reference names must correspond "
            "to prediction names, optionally followed by '_denoised'."
        )

    results: list[dict[str, str | float]] = []

    for index, (key, original_path, predicted_path) in enumerate(pairs, start=1):
        original_img = read_grayscale_image(original_path)
        predicted_img = read_grayscale_image(predicted_path)

        if original_img.shape != predicted_img.shape:
            print(
                f"Warning: skipped {original_path.name} and {predicted_path.name}; "
                f"shapes differ ({original_img.shape} versus {predicted_img.shape}).",
                file=sys.stderr,
            )
            continue

        psnr_value, ssim_value = calculate_metrics(original_img, predicted_img)
        results.append(
            {
                "image": key,
                "original_file": original_path.name,
                "predicted_file": predicted_path.name,
                "psnr_db": psnr_value,
                "ssim": ssim_value,
            }
        )

        psnr_text = "inf" if np.isinf(psnr_value) else f"{psnr_value:.2f}"
        print(
            f"[{index}/{len(pairs)}] {original_path.name} / {predicted_path.name} "
            f"- PSNR: {psnr_text} dB, SSIM: {ssim_value:.4f}"
        )

    if not results:
        raise ValueError("No valid image pair could be compared.")

    psnr_values = np.asarray([row["psnr_db"] for row in results], dtype=np.float64)
    ssim_values = np.asarray([row["ssim"] for row in results], dtype=np.float64)

    # Identical images legitimately have an infinite PSNR. Preserve that
    # result rather than replacing it with a finite sentinel value.
    avg_psnr = float(np.mean(psnr_values))
    avg_ssim = float(np.mean(ssim_values))

    avg_psnr_text = "inf" if np.isinf(avg_psnr) else f"{avg_psnr:.2f}"
    print(f"\nCompared images: {len(results)}")
    print(f"Average PSNR: {avg_psnr_text} dB")
    print(f"Average SSIM: {avg_ssim:.4f}")

    if csv_path is not None:
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=(
                    "image",
                    "original_file",
                    "predicted_file",
                    "psnr_db",
                    "ssim",
                ),
            )
            writer.writeheader()
            writer.writerows(results)
        print(f"Detailed results saved to: {csv_path}")

    return avg_psnr, avg_ssim


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calculate PSNR and SSIM for matching reference and predicted images."
    )
    parser.add_argument(
        "original_images_folder",
        type=Path,
        help="Folder containing the reference images.",
    )
    parser.add_argument(
        "predicted_images_folder",
        type=Path,
        help="Folder containing the predicted images.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Compare at most the first N matched image pairs.",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=None,
        help="Optional path for a CSV file containing the per-image metrics.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    try:
        compare_images(
            args.original_images_folder,
            args.predicted_images_folder,
            limit=args.limit,
            csv_path=args.csv,
        )
    except (FileNotFoundError, NotADirectoryError, ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
