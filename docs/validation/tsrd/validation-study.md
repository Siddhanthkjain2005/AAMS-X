# Accuracy across 250 validation recordings

On 15 December 2026, the existing MAG-NTS baseline averaged **88.46% prediction accuracy** across the 250 synthetic validation recordings in [the Alan Turing Institute's TSRD](https://huggingface.co/datasets/alan-turing-institute/turing-synthetic-radar-dataset) v1.4.1. The study evaluated an existing baseline. It produced no trained checkpoint or held-out test result.

| Archived measure | Mean | 95% bootstrap interval |
|---|---:|---:|
| Prediction accuracy | 88.46% | 88.14–88.77% |
| Balanced accuracy | 75.71% | 74.98–76.44% |
| All-band accuracy | 87.28% | 86.84–87.73% |
| All-band balanced accuracy | 83.73% | 83.29–84.19% |

The first two measures cover the observed subset. The other two cover all bands. Balanced accuracy weights the two classes equally. The [earlier 66-recording study](partial-study.md) used a different sample from the training split. Subtracting its results from these values cannot measure a training gain.

## What the audit verified

- The inventory matched all 3,000 expected converted filenames at revision `112dd8866f5dff5b015438c26227f7fe152e54d1`. The conversion failure log was empty.
- All 2,500 training and 250 validation records had distinct source hashes that matched the local release manifest. Their stored metadata matched the individual converted files. The original raw files were unavailable for a fresh hash check.
- The audit checked the 250 test filenames only. It left the test archive and individual test files unopened.
- The validation export contained 70 complete numeric tables across five baselines. Each table had 250 rows and six columns. The export omitted source IDs and seed values, so it cannot independently confirm the row order or seed identities.

## Reproducing the table

The [statistical audit](../../../scripts/tsrd_study/validation.py) verifies the SHA-256 of the private score export before opening it. It requires NumPy and a local copy of the original export. The repository excludes that file and all underlying recordings.

```sh
python -m scripts.tsrd_study.validation /path/to/baseline-val.npz
```

The script prints fractions. It averages six repeats within each recording, then weights all 250 recordings equally. It draws 250 rows with replacement for each of 20,000 bootstrap samples, reusing each draw across all four metrics. The intervals are the 2.5th and 97.5th percentiles of those means using NumPy 2.5.3 and `default_rng(20261215)`. Interpreting them as confidence intervals assumes independent recordings.

The input file's SHA-256 is `e1a9103e2fe367db5e49841b3d8749a3a92db15cff16e2863f559f58fb4a0a1c`. The [offline tests](../../../backend/tests/test_study_audits.py) exercise the checks with generated fixtures and require no private files.
