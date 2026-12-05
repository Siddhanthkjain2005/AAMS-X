"""Read class and observation provenance for the published spectrograms."""

import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import PurePosixPath
from zipfile import ZipFile


CLASSES = ("Empty", "TypeII", "TypeIII")
FILENAME = re.compile(r"(?P<station>.+)_(?P<date>\d{8})_(?P<time>\d{6})_\d{2}\.png")


@dataclass(frozen=True)
class Record:
    member: str
    filename: str
    label: int
    station: str
    utc_date: str


def read_records(archive: ZipFile) -> list[Record]:
    records = []
    for member in sorted(archive.namelist()):
        path = PurePosixPath(member)
        if path.parts[1:3] != ("DATA", "Pytorch data") or path.suffix != ".png":
            continue
        if len(path.parts) == 6 and path.parts[3:5] == ("TestM", "Test"):
            prefix, filename = path.name[0], path.name[1:]
            label = ("0", "1", "2").index(prefix)
        elif len(path.parts) == 7 and path.parts[3] == "Dataset_Comparison" and path.parts[4] in {"train", "val"}:
            label, filename = CLASSES.index(path.parts[5]), path.name
        else:
            raise ValueError(f"Unexpected archive layout: {member}")
        records.append(_record(member, filename, label))
    return records


def _record(member: str, filename: str, label: int) -> Record:
    match = FILENAME.fullmatch(filename)
    if match is None:
        raise ValueError(f"Missing observation metadata in {member}")
    date = datetime.strptime(match["date"] + match["time"], "%Y%m%d%H%M%S").date()
    return Record(member, filename, label, match["station"], date.isoformat())
