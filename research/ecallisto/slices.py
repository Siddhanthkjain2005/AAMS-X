"""Break down held-out solar classification errors by class and station."""

from collections import Counter, defaultdict

from .predictions import Prediction
from .records import CLASSES


def error_slices(rows: list[Prediction], minimum_station_images: int = 15) -> dict:
    by_station = defaultdict(list)
    for row in rows:
        by_station[row.station].append(row)
    stations = {}
    for name, group in sorted(by_station.items()):
        if len(group) >= minimum_station_images:
            correct = sum(row.label == row.predicted for row in group)
            stations[name] = {"images": len(group), "utc_days": len({row.day for row in group}),
                              "accuracy": correct / len(group)}

    classes = {}
    for i, label in enumerate(CLASSES):
        counts = Counter(row.predicted for row in rows if row.label == i)
        classes[label] = {
            "support": sum(counts.values()), "correct": counts[i],
            "misclassified_as": {name: counts[j] for j, name in enumerate(CLASSES) if j != i},
        }
    return {"class_errors": classes, "station_minimum_images": minimum_station_images,
            "station_count": len(by_station), "reported_stations": stations}
