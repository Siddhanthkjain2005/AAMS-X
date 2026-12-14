# Official TSRD evaluation

SIH problem statement 26055 specifies the Alan Turing Institute radar dataset hosted on Hugging Face. This project uses the installed official synthetic validation recording `tsrd_val_stare_config_0.h5`, not generated data under an official badge.

648,034 retained PDWs, no pulse truncation. Source SHA-256: `d25a4189f287ca044f46718baea7471eb1f9ab766b7715c738bb8edf8ac1e474`.

Executed: 24 paired worlds and 192 policy evaluations. All eight algorithms use the same immutable source/noise world within each seed and the same receiver budget. Seeds 42–47, 64 frequency bands, 240 evaluated time slots. Native source time/frequency coordinates determine the effective receiver geometry. Four instantaneous bandwidth budgets:

| Budget | Fixed sweep recall | MAG-NTS recall | Thompson recall |
|---|---:|---:|---:|
| 2 / 64 bands | 2.71% | 13.27% | 15.83% |
| 4 / 64 bands | 5.47% | 31.48% | 36.75% |
| 8 / 64 bands | 11.07% | 37.38% | 39.55% |
| 16 / 64 bands | 21.96% | 52.34% | 55.30% |

Values are means across six seeds. MAG-NTS beats fixed sweep here, but Thompson performs better on this recording. Do not claim universal superiority. Full statistics, Student-t confidence intervals, paired differences and all ablations are in `report.json` and `width-*.json`. Per-seed measurements are in `width-*.csv`. Every saved replay passed registry and trace checksum validation.

## Scope of the evidence

All 24 world runs reuse one official synthetic validation recording. The six seeds per bandwidth vary modeled receiver noise and policy randomness. The confidence intervals and paired differences describe that variation conditional on the recording. The independent recording count is one, so these intervals do not estimate uncertainty across recordings.

The [publisher's dataset card](https://huggingface.co/datasets/alan-turing-institute/turing-synthetic-radar-dataset) lists 6,000 pulse trains across stare and scan receiver modes. Each mode has 2,500 training, 250 validation, and 250 test trains. The archive on this page contains an evaluation of one stare-mode validation train and provides no evidence of full-dataset training or held-out test performance.

Receiver energy is simulated over the archived pulse occupancy. AAMS-X recall measures the fraction of occupied time-frequency cells recovered, while the publisher's deinterleaving challenge measures how well individual pulses are grouped by emitter. Conditional interception delay excludes episodes that were never intercepted.

## Separate v1.4.1 accuracy studies

Two later audits examined saved prediction accuracy. Their samples and metrics differ from the single-recording recall benchmark above.

- [14 December 2026 · 66 completed training recordings](partial-study.md) examines file-size imbalance and the uncertainty of an interrupted study.
- [15 December 2026 · 250 validation recordings](validation-study.md) reports the existing baseline and its recording-level intervals.

Neither study establishes a training gain or a held-out test score.

## Verify the archived results

Run the archive audit from the project root with Python 3.11 or later. It reads the checked-in exports and needs only the Python standard library.

```sh
python scripts/audit_tsrd_archive.py
python -m unittest discover -s scripts -p test_audit_tsrd_archive.py
```

The audit found one recorded source hash, four bandwidth budgets, 24 world runs, and 192 policy evaluations. It checked that the per-budget JSON files match the combined report, that each configured seed and policy has a corresponding CSV row, and that saved recall agrees with the underlying counts to six decimal places. It compares the source hash recorded in the exports. Verifying the raw HDF5 itself would require hashing that separate file.

## Original benchmark reproduction

Reproduce from the project root:

```sh
PYTHONPATH=. .venv/bin/python scripts/validate_official_tsrd.py
.venv/bin/python -m pytest backend/tests -q
```

Publisher: https://huggingface.co/datasets/alan-turing-institute/turing-synthetic-radar-dataset
