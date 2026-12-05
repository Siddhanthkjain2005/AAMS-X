"""Cross-check the saved TSRD benchmark exports without rerunning them."""

import argparse
import csv
import json
import math
import re
from pathlib import Path


DEFAULT_ARCHIVE = Path(__file__).resolve().parents[1] / "docs" / "validation" / "tsrd"


def audit_archive(directory: Path) -> dict:
    report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
    source = report["dataset"]
    source_hash = source["source_sha256"]
    if not re.fullmatch(r"[0-9a-f]{64}", source_hash):
        raise ValueError("report.json: invalid source SHA-256")

    widths = []
    world_count = evaluation_count = 0
    for benchmark in report["benchmarks"]:
        config = benchmark["config"]
        width = config["receiver"]["window_width"]
        label = f"width-{width}"
        if width in widths:
            raise ValueError(f"report.json: duplicate {label} benchmark")
        widths.append(width)

        width_report = json.loads((directory / f"{label}.json").read_text(encoding="utf-8"))
        if width_report != benchmark:
            raise ValueError(f"{label}.json differs from report.json")

        seeds = range(config["seed"], config["seed"] + config["runs"])
        expected_runs = {(scenario, seed) for scenario in config["scenarios"] for seed in seeds}
        runs = benchmark["results"]
        actual_runs = {(run["scenario"], run["seed"]) for run in runs}
        if actual_runs != expected_runs or len(runs) != len(expected_runs):
            raise ValueError(f"{label}: missing, duplicate, or unexpected world")

        algorithms = set(config["algorithms"])
        expected = {}
        for run in runs:
            if run["dataset"]["source_sha256"] != source_hash:
                raise ValueError(f"{label}: world uses a different source SHA-256")
            if set(run["metrics"]) != algorithms:
                raise ValueError(f"{label}: world does not contain every configured policy")
            for policy, metrics in run["metrics"].items():
                key = (benchmark["id"], run["experiment_id"], run["scenario"], run["seed"], policy)
                recall = metrics["recall"]
                count = metrics["true_positives"]
                total = metrics["total_active_cells"]
                if not (0 <= count <= total and total > 0):
                    raise ValueError(f"{label}: invalid recall counts for {key}")
                if not math.isclose(recall, count / total, rel_tol=0, abs_tol=0.0000005):
                    raise ValueError(f"{label}: archived recall disagrees with counts for {key}")
                expected[key] = recall

        with (directory / f"{label}.csv").open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                key = (
                    row["benchmark_id"], row["experiment_id"], row["scenario"],
                    int(row["seed"]), row["algorithm"],
                )
                if key not in expected:
                    raise ValueError(f"{label}.csv: duplicate or unexpected row {key}")
                if float(row["recall"]) != expected.pop(key):
                    raise ValueError(f"{label}.csv: recall differs from JSON for {key}")
        if expected:
            raise ValueError(f"{label}.csv: missing {len(expected)} policy evaluations")

        world_count += len(runs)
        evaluation_count += len(runs) * len(algorithms)

    if not widths:
        raise ValueError("report.json: no benchmarks to audit")
    return {
        "source_recordings": 1,
        "source_sha256": source_hash,
        "window_widths": sorted(widths),
        "world_runs": world_count,
        "policy_evaluations": evaluation_count,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    args = parser.parse_args()
    try:
        summary = audit_archive(args.archive)
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        parser.exit(1, f"Archive audit failed: {exc}\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
