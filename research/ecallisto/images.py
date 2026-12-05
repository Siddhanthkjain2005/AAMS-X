"""Convert the publisher's processed solar spectrograms to luminance arrays."""

from io import BytesIO
from zipfile import ZipFile

import numpy as np
from PIL import Image

from .records import Record


IMAGE_SIZE = 96


def load_image(source) -> np.ndarray:
    with Image.open(source) as image:
        resized = image.convert("L").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.float32) / 255.0


def load_images(archive: ZipFile, records: list[Record]) -> np.ndarray:
    return np.stack([load_image(BytesIO(archive.read(record.member))) for record in records])
