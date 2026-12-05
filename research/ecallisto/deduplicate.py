"""Resolve repeated observations before selecting a benchmark partition."""

import hashlib
from collections import defaultdict
from zipfile import ZipFile

from .records import Record


def deduplicate(archive: ZipFile, records: list[Record]) -> tuple[list[Record], dict[str, int]]:
    digests = [hashlib.sha256(archive.read(record.member)).digest() for record in records]
    file_labels = defaultdict(set)
    hash_labels = defaultdict(set)
    for record, digest in zip(records, digests):
        file_labels[record.filename].add(record.label)
        hash_labels[digest].add(record.label)

    unique = []
    seen_files, seen_hashes = set(), set()
    conflicts = duplicates = 0
    for record, digest in zip(records, digests):
        if len(file_labels[record.filename]) > 1 or len(hash_labels[digest]) > 1:
            conflicts += 1
            continue
        if record.filename in seen_files or digest in seen_hashes:
            duplicates += 1
        else:
            unique.append(record)
        seen_files.add(record.filename)
        seen_hashes.add(digest)
    return unique, {"label_conflicts": conflicts, "duplicates": duplicates}
