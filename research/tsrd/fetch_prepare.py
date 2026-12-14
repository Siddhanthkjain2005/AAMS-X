"""Fetch gated TSRD stare files one at a time and checkpoint compact grids.

Requires publisher approval and an immutable dataset commit. HF_TOKEN, Google
Secret Manager or Azure Key Vault supplies the token. Local staging holds only
one source HDF5 at a time; optional raw output preserves it for deinterleaving.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

from .prepare import SPLITS, digest, prepare_file

REPO = "alan-turing-institute/turing-synthetic-radar-dataset"


def _token() -> str:
    token = os.getenv("HF_TOKEN")
    if token:
        return token
    resource = os.getenv("TSRD_GCP_SECRET_RESOURCE")
    if resource:
        from google.cloud import secretmanager

        response = secretmanager.SecretManagerServiceClient().access_secret_version(
            request={"name": resource})
        return response.payload.data.decode("utf-8")
    vault = os.getenv("TSRD_KEY_VAULT_URL")
    if not vault:
        raise RuntimeError("Set HF_TOKEN, TSRD_GCP_SECRET_RESOURCE or TSRD_KEY_VAULT_URL")
    from azure.identity import DefaultAzureCredential
    from azure.keyvault.secrets import SecretClient

    return SecretClient(vault_url=vault, credential=DefaultAzureCredential()).get_secret(
        "hf-tsrd-read-token").value


def _write_manifest(out: Path, manifest: dict) -> None:
    out.mkdir(parents=True, exist_ok=True)
    temporary = out / "manifest.json.part"
    temporary.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    temporary.replace(out / "manifest.json")


def fetch_prepare(out: Path, staging: Path, *, revision: str, slots: int = 240,
                  bands: int = 64, pilot_limit_per_split: int | None = None,
                  retain_raw: bool = False, raw_out: Path | None = None) -> dict:
    if not revision or revision in {"main", "latest"}:
        raise ValueError("Pin an immutable publisher commit")
    if pilot_limit_per_split is not None and pilot_limit_per_split < 1:
        raise ValueError("Pilot limit must be positive")
    if retain_raw and raw_out is not None:
        raise ValueError("Use either retained staging or a separate raw output")
    from huggingface_hub import HfApi, hf_hub_download

    token = _token()
    files = HfApi().list_repo_files(REPO, repo_type="dataset", revision=revision, token=token)
    by_split = {split: [] for split in SPLITS.values()}
    for name in files:
        parts = Path(name).parts
        if len(parts) == 3 and parts[0] == "stare" and parts[1] in SPLITS and parts[2].endswith(".h5"):
            by_split[SPLITS[parts[1]]].append(name)
    if any(not paths for paths in by_split.values()):
        raise ValueError("Pinned revision lacks a complete stare train/val/test tree")
    selected = []
    for split in ("train", "val", "test"):
        names = sorted(by_split[split])
        selected.extend(names[:pilot_limit_per_split] if pilot_limit_per_split else names)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["revision"], manifest["slots"], manifest["bands"],
            manifest.get("pilot_limit_per_split")) != (revision, slots, bands, pilot_limit_per_split):
            raise ValueError("Existing output uses a different dataset revision, geometry or pilot limit")
    else:
        manifest = {"schema_version": 1, "publisher": REPO, "revision": revision,
                    "mode": "stare", "slots": slots, "bands": bands,
                    "frequency_range_mhz": [0, 18_000.0],
                    "occupancy": "At least one retained publisher PDW per time-frequency cell",
                    "pilot_limit_per_split": pilot_limit_per_split, "recordings": []}
    completed = {row["source_path"]: row for row in manifest["recordings"]}
    for index, name in enumerate(selected, 1):
        if name in completed:
            row = completed[name]
            artifact = (out / row["artifact"]).resolve()
            raw_path = ((raw_out / name) if raw_out is not None else (staging / name))
            raw_present = raw_path.is_file()
            if (retain_raw or raw_out is not None) and raw_present and digest(raw_path) != row["source_sha256"]:
                raise ValueError(f"Retained raw source checksum mismatch: {name}")
            if (artifact.is_relative_to(out.resolve()) and artifact.exists() and
                    digest(artifact) == row["artifact_sha256"] and
                    (not retain_raw and raw_out is None or raw_present)):
                continue
        path = Path(hf_hub_download(repo_id=REPO, filename=name, repo_type="dataset",
                                    revision=revision, token=token, local_dir=staging))
        try:
            if not path.resolve().is_relative_to(staging.resolve()):
                raise ValueError("Download escaped staging directory")
            row = prepare_file(path, staging, out, slots=slots, bands=bands, chunk_rows=100_000)
            if raw_out is not None:
                destination = (raw_out / name).resolve()
                if not destination.is_relative_to(raw_out.resolve()):
                    raise ValueError("Raw output escaped destination directory")
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, destination)
                if digest(destination) != row["source_sha256"]:
                    raise ValueError(f"Raw output checksum mismatch: {name}")
            completed[name] = row
            manifest["recordings"] = [completed[key] for key in sorted(completed)]
            _write_manifest(out, manifest)
            print(f"[{index}/{len(selected)}] {name}: {row['source_pulses']:,} PDWs", flush=True)
        finally:
            if not retain_raw and path.resolve().is_relative_to(staging.resolve()):
                path.unlink(missing_ok=True)
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--staging", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--slots", type=int, default=240)
    parser.add_argument("--bands", type=int, default=64)
    parser.add_argument("--pilot-limit-per-split", type=int)
    parser.add_argument("--retain-raw", action="store_true",
                        help="retain gated HDF5 in private cloud output for deinterleaving")
    parser.add_argument("--raw-out", type=Path,
                        help="copy raw HDF5 to private cloud output, then clear local staging")
    args = parser.parse_args()
    result = fetch_prepare(args.out, args.staging, revision=args.revision,
                           slots=args.slots, bands=args.bands,
                           pilot_limit_per_split=args.pilot_limit_per_split,
                           retain_raw=args.retain_raw, raw_out=args.raw_out)
    print(f"Prepared {len(result['recordings'])} independent recordings", flush=True)


if __name__ == "__main__":
    main()
