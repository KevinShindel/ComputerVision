"""Download the Zurich AGZ MAV dataset into the project ``dataset`` folder.

Usage:
    python fetch_data.py demo
    python fetch_data.py full

If no mode is supplied, the demo subset is downloaded.
"""

import argparse
import pathlib
import shutil
import sys
import tempfile
import urllib.request
import zipfile


DEMO_DATASET_URL = "https://download.ifi.uzh.ch/rpg/AGZ_data/AGZ_subset.zip"
FULL_DATASET_URL = "https://download.ifi.uzh.ch/rpg/AGZ_data/AGZ.zip"

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
TARGET_FOLDER = PROJECT_ROOT / "dataset"
DATASET_URLS = {
    "demo": DEMO_DATASET_URL,
    "full": FULL_DATASET_URL,
}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download the Zurich AGZ MAV visual-odometry dataset."
    )
    parser.add_argument(
        "mode",
        nargs="?",
        choices=tuple(DATASET_URLS),
        default="demo",
        help="Dataset to download (default: demo)",
    )
    return parser


def _safe_extract(zip_ref: zipfile.ZipFile, destination: pathlib.Path) -> None:
    """Extract a ZIP archive while preventing paths from escaping destination."""
    destination = destination.resolve()

    for member in zip_ref.infolist():
        member_path = (destination / member.filename).resolve()
        if destination not in member_path.parents and member_path != destination:
            raise ValueError(f"Unsafe path in dataset archive: {member.filename}")

    zip_ref.extractall(destination)


def _unwrap_single_root_folder(extracted_folder: pathlib.Path) -> pathlib.Path:
    """Move contents out of a ZIP's single wrapper folder into extracted_folder."""
    extracted_folder = pathlib.Path(extracted_folder)

    while True:
        entries = list(extracted_folder.iterdir())
        if len(entries) != 1 or not entries[0].is_dir():
            break

        wrapper = entries[0]
        for child in list(wrapper.iterdir()):
            shutil.move(str(child), str(extracted_folder / child.name))
        wrapper.rmdir()

    return extracted_folder


def _format_bytes(num_bytes: int) -> str:
    """Format a byte count as a compact human-readable string."""
    value = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if value < 1024 or unit == "GB":
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} {unit}"
        value /= 1024
    return f"{value:.1f} GB"


def _show_download_progress(downloaded: int, total: int | None) -> None:
    """Display a single-line download progress tracker."""
    if total:
        percent = min(100, downloaded * 100 / total)
        filled = int(30 * downloaded / total)
        bar = "=" * filled + "-" * (30 - filled)
        sys.stdout.write(
            f"\rDownloading: [{bar}] {percent:5.1f}% "
            f"({_format_bytes(downloaded)} / {_format_bytes(total)})"
        )
    else:
        sys.stdout.write(f"\rDownloading: {_format_bytes(downloaded)}")
    sys.stdout.flush()


def load(url: str, target_folder: pathlib.Path = TARGET_FOLDER) -> pathlib.Path:
    """Download *url* to a temporary ZIP file and extract it into target_folder."""
    target_folder = pathlib.Path(target_folder)

    print("Downloading dataset...")
    with tempfile.TemporaryDirectory(prefix="agz-download-") as temporary_directory:
        temporary_directory = pathlib.Path(temporary_directory)
        archive_path = temporary_directory / pathlib.Path(url).name

        with urllib.request.urlopen(url) as response:
            content_length = response.headers.get("Content-Length")
            total = int(content_length) if content_length else None
            downloaded = 0

            with archive_path.open("wb") as archive_file:
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    archive_file.write(chunk)
                    downloaded += len(chunk)
                    _show_download_progress(downloaded, total)

        sys.stdout.write("\n")

        if not zipfile.is_zipfile(archive_path):
            raise RuntimeError("The downloaded file is not a valid ZIP archive.")

        staging_folder = temporary_directory / "dataset"
        staging_folder.mkdir()

        print("Extracting dataset...")
        with zipfile.ZipFile(archive_path, "r") as zip_ref:
            _safe_extract(zip_ref, staging_folder)

        _unwrap_single_root_folder(staging_folder)

        if target_folder.exists():
            print("Deleting existing dataset...")
            if target_folder.is_dir():
                shutil.rmtree(target_folder)
            else:
                target_folder.unlink()

        target_folder.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(staging_folder), str(target_folder))

    print("Downloading complete...")
    return target_folder


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    load(DATASET_URLS[args.mode])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
