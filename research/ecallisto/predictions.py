"""Read and validate the benchmark's per-image probability export."""

import csv
import math
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from .records import CLASSES


@dataclass(frozen=True)
class Prediction:
    split: str
    model: str
    filename: str
    day: str
    station: str
    label: int
    probabilities: tuple[float, ...]

    @property
    def predicted(self) -> int:
        return max(range(len(self.probabilities)), key=self.probabilities.__getitem__)


def read_predictions(path: Path) -> list[Prediction]:
    rows = []
    seen = set()
    required = {"split", "model", "file", "utc_date", "station", "label", "prediction", *CLASSES}
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if not required <= set(reader.fieldnames or ()):
            raise ValueError("Prediction CSV is missing required fields")
        for row in reader:
            try:
                values = tuple(float(row[name]) for name in CLASSES)
                label, predicted = int(row["label"]), int(row["prediction"])
                day = date.fromisoformat(row["utc_date"]).isoformat()
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid prediction data on CSV line {reader.line_num}") from exc
            split, model, filename, station = row["split"], row["model"], row["file"], row["station"]
            key = (split, model, filename)
            record = Prediction(split, model, filename, day, station, label, values)
            if key in seen or split not in {"validation", "test"} or not all((model, filename, station)):
                raise ValueError(f"Duplicate or incomplete prediction on CSV line {reader.line_num}")
            if not (0 <= label < len(CLASSES) and predicted == record.predicted
                    and all(0 <= p <= 1 for p in values) and math.isclose(sum(values), 1, abs_tol=1e-6)):
                raise ValueError(f"Invalid class or probabilities on CSV line {reader.line_num}")
            seen.add(key)
            rows.append(record)
    if not rows:
        raise ValueError("Prediction export is empty")
    return rows
