"""Package the civilian benchmark for a private Kaggle GPU notebook."""

import argparse
import json
import re
from pathlib import Path


NOTEBOOK = "ecallisto-solar-classes.ipynb"
MODULES = (
    "analysis", "audit", "augment", "baselines", "benchmark", "cnn", "deduplicate", "features", "finetune",
    "images", "metrics", "predictions", "records", "source", "split", "training", "transfer", "transformer",
)


def write_bundle(output: Path, owner: str, slug: str, epochs: int, models: list[str] | None = None) -> None:
    here = Path(__file__).parent
    sources = {name: (here / f"{name}.py").read_text(encoding="utf-8") for name in MODULES}
    bootstrap = f"""from pathlib import Path
import os, subprocess, sys
workspace = Path('/tmp/aams-x-ecallisto')
workspace.mkdir(parents=True, exist_ok=True)
os.chdir(workspace)
os.environ['TORCH_HOME'] = str(workspace / 'torch-cache')
results = '/kaggle/working/ecallisto-results'
package = Path('research/ecallisto')
package.mkdir(parents=True, exist_ok=True)
for name, code in {sources!r}.items():
    (package / (name + '.py')).write_text(code, encoding='utf-8')
"""
    commands = f"""def run(module, *arguments):
    subprocess.run([sys.executable, '-m', 'research.ecallisto.' + module, *arguments], check=True)

run('source', 'solar-v1.1.zip')
models = {models!r}
run('benchmark', '--archive', 'solar-v1.1.zip', '--output', results,
    '--device', 'cuda', '--epochs', '{epochs}', '--checkpoints',
    *(['--models', *models] if models else []))
run('audit', results)
if not models or 'logistic' in models:
    run('analysis', results)
"""
    notebook = {
        "cells": [
            {"id": "solar-purpose", "cell_type": "markdown", "metadata": {}, "source": [
                "# e-CALLISTO solar radio burst classification\n",
                "Public le Roux Zenodo release. UTC-day holdout, class metrics, and checkpoint outputs.",
            ]},
            {"id": "solar-setup", "cell_type": "code", "metadata": {}, "execution_count": None,
             "outputs": [], "source": bootstrap.splitlines(keepends=True)},
            {"id": "solar-run", "cell_type": "code", "metadata": {}, "execution_count": None,
             "outputs": [], "source": commands.splitlines(keepends=True)},
        ],
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "nbformat": 4, "nbformat_minor": 5,
    }
    metadata = {
        "id": f"{owner}/{slug}", "title": slug.replace("-", " ").title(), "code_file": NOTEBOOK,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_internet": True, "dataset_sources": [],
    }
    output.mkdir(parents=True, exist_ok=True)
    for file, value in ((NOTEBOOK, notebook), ("kernel-metadata.json", metadata)):
        (output / file).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--owner", required=True, help="Your Kaggle username")
    parser.add_argument("--slug", default="e-callisto-solar-burst-classification")
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--models", nargs="+", help="Optional list of benchmark model names")
    args = parser.parse_args()
    if args.epochs < 1 or not re.fullmatch(r"[a-zA-Z0-9_-]+", args.owner) or not re.fullmatch(r"[a-z0-9-]+", args.slug):
        parser.error("Specify a valid Kaggle owner, lowercase slug, and positive number of epochs")
    write_bundle(args.output, args.owner, args.slug, args.epochs, args.models)


if __name__ == "__main__":
    main()
