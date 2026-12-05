"""Fetch and verify the published le Roux e-CALLISTO spectrogram archive."""

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
from urllib.request import urlopen


SOURCE_DOI = "10.5281/zenodo.15754977"
SOURCE_URL = (
    "https://zenodo.org/api/records/15754977/files/"
    "Hermanlrx/SRBClassificationCodeAndData-V1.1.zip/content"
)
SOURCE_SHA256 = "f76963cede26dc77ce9bb7b94d29792fdf148a9b3599a40899ee31062f1c85bb"


def verify_archive(path: Path) -> None:
    with path.open("rb") as archive:
        actual = hashlib.file_digest(archive, "sha256").hexdigest()
    if actual != SOURCE_SHA256:
        raise ValueError(f"{path}: SHA-256 {actual} does not match the pinned release")


def download_archive(path: Path) -> None:
    if path.is_file():
        verify_archive(path)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as file:
        staged = Path(file.name)
    try:
        with urlopen(SOURCE_URL, timeout=90) as source, staged.open("wb") as destination:
            shutil.copyfileobj(source, destination)
        verify_archive(staged)
        os.replace(staged, path)
    finally:
        staged.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    download_archive(args.archive)
    print(f"Verified {args.archive} ({SOURCE_DOI})")


if __name__ == "__main__":
    main()
