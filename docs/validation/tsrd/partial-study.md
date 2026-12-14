# What the 66 completed training recordings tell us

On 14 December 2026, an offline study stopped after 66 of 2,500 training recordings in TSRD v1.4.1. The archived MAG-NTS baseline made **334,067 correct predictions in 380,160 cases**. Each recording contributed six repeats of 960 cases. No model was fitted in this run.

| Measure | Mean | 95% range assuming independent cases | 95% range resampling recordings |
|---|---:|---:|---:|
| Accuracy | 87.88% | 87.77–87.98% | 86.90–88.71% |
| Balanced accuracy | 76.31% | 76.14–76.49% | 74.82–77.90% |

Balanced accuracy gives the two classes equal weight within each recording, then averages over recordings. Both classes occurred in every completed recording.

## Why the ranges differ

Differences between recordings accounted for 94.68% of the observed variation in repeat accuracy. The independent-case calculation uses a normal approximation that ignores this grouping. The [whole-recording bootstrap](https://doi.org/10.1111/j.1467-9868.2007.00593.x) keeps all six repeats together. Its central range for accuracy is 8.72 times as wide.

The audit drew 66 recordings with replacement 100,000 times, using NumPy PCG64 with seed 20261214. The table gives the 2.5th and 97.5th percentiles of the resulting means. These ranges describe the 66 completions. Extending them to the full split would require independent, representative recordings.

## Which recordings finished

The [Alan Turing Institute release manifest](https://huggingface.co/api/datasets/alan-turing-institute/turing-synthetic-radar-dataset/revision/112dd8866f5dff5b015438c26227f7fe152e54d1?blobs=true) gives the sizes of both files for each recording. Grouping all 2,500 training pairs by combined file size shows the imbalance.

| Pair size | Completed | Accuracy | Balanced accuracy |
|---|---:|---:|---:|
| Smallest quarter | 25 of 625 | 86.51% | 81.22% |
| Second quarter | 17 of 625 | 88.51% | 74.72% |
| Third quarter | 17 of 625 | 88.66% | 72.65% |
| Largest quarter | 7 of 625 | 89.31% | 71.56% |

Giving the four size groups equal weight moves accuracy to 88.25% and balanced accuracy to 75.04% with exactly the same predictions. The 2,434 unscored recordings remain unknown. Reweighting cannot establish how they would have scored.

## Reproduction

The [audit script](../../../scripts/tsrd_study/uncertainty.py) needs NumPy and private copies of both original checkpoint files, `checkpoint-0050.zip` and `checkpoint-interrupted.zip`. It checks the archive and receipt hashes before printing aggregate results. The repository excludes the checkpoints.

```sh
python -m scripts.tsrd_study.uncertainty --archive /path/to/checkpoint-directory
```
