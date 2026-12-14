"""Render a Vertex AI CustomJob config; submission is an explicit separate step.

This command performs no Google Cloud API calls unless --submit is supplied.
The caller must check billing, NVIDIA quota, dataset access and the cost limit.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def job_spec(*, stage: str, image: str, bucket: str, prefix: str, revision: str,
             project: str, pilot_limit: int | None = None, algorithm: str = "dqn",
             width: int = 32, secret_resource: str | None = None) -> dict:
    if stage not in {"prepare", "prior", "rl", "cluster"}:
        raise ValueError("Unknown TSRD stage")
    if not all((image, bucket, prefix, revision, project)):
        raise ValueError("Image, bucket, prefix, revision and project are required")
    if pilot_limit is not None and pilot_limit < 1:
        raise ValueError("Pilot limit must be positive")
    if stage == "rl" and (algorithm not in {"dqn", "ppo"} or width not in {4, 32}):
        raise ValueError("Select DQN/PPO and a declared 4- or 32-band target")
    if stage == "prepare" and not secret_resource:
        raise ValueError("Prepare job needs a Google Secret Manager token resource")
    if (not revision.replace("-", "").isalnum() or
            not prefix or prefix.startswith("/") or
            any(part in {"", ".", ".."} for part in prefix.split("/"))):
        raise ValueError("Invalid revision or run prefix")
    root = f"/gcs/{bucket}/{prefix}/{revision}"
    grids = f"{root}/grids"
    reports = f"{root}/reports"
    commands = {
        "prepare": ("research.tsrd.fetch_prepare",
                    ["--out", grids, "--staging", "/tmp/tsrd-staging",
                     "--raw-out", f"{root}/raw", "--revision", revision]),
        "prior": ("research.tsrd.train_eval",
                  ["--grids", grids, "--out", f"{reports}/prior.json"]),
        "rl": ("research.tsrd.rl",
               ["--grids", grids, "--out", f"{reports}/{algorithm}-{width}",
                "--algorithm", algorithm, "--width", str(width), "--require-gpu"]),
        "cluster": ("research.tsrd.deinterleave_baselines",
                    ["--raw-root", f"{root}/raw", "--grid-manifest",
                     f"{grids}/manifest.json", "--out", f"{reports}/cluster.json"]),
    }
    module, args = commands[stage]
    if stage == "prepare" and pilot_limit is not None:
        args += ["--pilot-limit-per-split", str(pilot_limit)]
    container = {"imageUri": image, "command": ["python", "-m", module], "args": args}
    if stage == "prepare":
        container["env"] = [{"name": "TSRD_GCP_SECRET_RESOURCE", "value": secret_resource}]
    machine = {"machineType": "n1-standard-4" if stage == "rl" else "n2-standard-4"}
    if stage == "rl":
        machine.update(acceleratorType="NVIDIA_TESLA_T4", acceleratorCount=1)
    return {"workerPoolSpecs": [{"machineSpec": machine,
                                 "replicaCount": 1,
                                 "diskSpec": {"bootDiskType": "pd-ssd", "bootDiskSizeGb": 250},
                                 "containerSpec": container}]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["prepare", "prior", "rl", "cluster"], required=True)
    parser.add_argument("--project", required=True)
    parser.add_argument("--region", default="us-central1")
    parser.add_argument("--bucket", required=True)
    parser.add_argument("--image", required=True)
    parser.add_argument("--prefix", default="aams-x/tsrd/full")
    parser.add_argument("--revision", required=True)
    parser.add_argument("--pilot-limit-per-split", type=int)
    parser.add_argument("--algorithm", choices=["dqn", "ppo"], default="dqn")
    parser.add_argument("--width", type=int, default=32)
    parser.add_argument("--secret-resource")
    parser.add_argument("--service-account")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--submit", action="store_true", help="create billable Vertex AI job")
    args = parser.parse_args()
    spec = job_spec(stage=args.stage, image=args.image, bucket=args.bucket,
                    prefix=args.prefix, revision=args.revision, project=args.project,
                    pilot_limit=args.pilot_limit_per_split, algorithm=args.algorithm,
                    width=args.width, secret_resource=args.secret_resource)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(spec, indent=2), encoding="utf-8")
    print(f"Wrote {args.out}")
    if args.submit:
        command = ["gcloud", "ai", "custom-jobs", "create", "--project", args.project,
                   "--region", args.region, "--display-name", f"aams-tsrd-{args.stage}",
                   "--config", str(args.out)]
        if args.service_account:
            command += ["--service-account", args.service_account]
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
