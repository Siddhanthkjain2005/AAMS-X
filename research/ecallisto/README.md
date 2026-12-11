# e-CALLISTO solar-radio burst classification

This standalone experiment classifies processed e-CALLISTO solar spectrograms as **Empty**, **Type II**, or **Type III**. The dataset comes from the [versioned le Roux et al. release](https://doi.org/10.5281/zenodo.15754977), with observations from the [e-CALLISTO network and FHNW archive](https://www.e-callisto.org/Data/data.html). The associated [paper](https://arxiv.org/abs/2512.11487) describes the collection and source preprocessing.

The benchmark takes the PyTorch image copy from that archive and checks both original filenames and image contents for duplicates and label conflicts. Five stratified UTC-day groups yield a training set of three folds and one fold each for validation and testing. All stations and times from a single UTC day share a partition. The released train, validation, and test file layouts contribute labels and provenance; the benchmark uses a new date split.

The CNN and Transformer checkpoints are chosen by validation macro F1. The final comparison uses that same metric to select a model or a probability ensemble on validation. The held-out accuracy interval resamples UTC days and measures the paired accuracy difference against logistic regression. Raw score vectors are model outputs without probability calibration.

## GPU fine-tuning results

A free Kaggle Tesla T4 run fine-tuned ResNet-18 and EfficientNet-B0 for 16 epochs each. Validation macro F1 selected **fine-tuned ResNet-18** at epoch 9. On the same 816-image holdout, it correctly classified 704 images, up from 654 for the original ensemble.

| Model | Validation macro F1 | Test accuracy | Test macro F1 | Type III recall |
|---|---:|---:|---:|---:|
| Original CPU ensemble | 0.794 | 80.1% | 0.792 | 66.9% |
| Fine-tuned ResNet-18 | 0.857 | 86.3% | 0.858 | 79.9% |
| Fine-tuned EfficientNet-B0 with augmentation | 0.614 | 56.0% | 0.560 | 54.7% |

The paired 95% day-bootstrap interval for the 6.1 percentage-point accuracy gain was +3.5 to +9.2 points. The [GPU results](reference-gpu-finetune.json) include all candidates, including blends, along with software versions, training curves, and the validation-selected checkpoint.

## Reference CPU run

The experiment used all 3,561 eligible images across 2,106 training, 639 validation, and 816 held-out images. The test set spans 73 UTC days. Both CNN configurations and the Transformer trained for 18 epochs with seed 42. ResNet-18 used frozen features.

| Model | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|
| Majority class | 0.155 | 28.2% | 0.147 |
| Logistic regression | 0.692 | 68.6% | 0.684 |
| Extra Trees | 0.762 | 76.6% | 0.764 |
| CNN without augmentation | 0.760 | 75.4% | 0.740 |
| CNN with augmentation | 0.744 | 74.3% | 0.725 |
| Patch Transformer | 0.662 | 65.9% | 0.645 |
| ResNet-18 transfer | 0.723 | 73.9% | 0.730 |
| Probability ensemble | 0.794 | 80.1% | 0.792 |

Validation selected an equal-weight ensemble of **Extra Trees, the CNN without augmentation, and ResNet-18 transfer**. Its test accuracy was **80.1%**, compared with **68.6%** for logistic regression (+11.5 percentage points, paired 95% day-bootstrap interval +7.6 to +16.2 points). Its recalls were 85.7% for Empty, 86.4% for Type II, and 66.9% for Type III. The [machine-readable run](reference-cpu.json) records the per-class scores, confusion matrices, software versions, training curves, and model selection.

## Run locally

Use Python 3.11 or later. Model packages are independent of the AAMS-X server environment.

```sh
python -m pip install -r research/ecallisto/requirements.txt
python -m research.ecallisto.source work/solar-v1.1.zip
python -m research.ecallisto.benchmark --archive work/solar-v1.1.zip --output work/solar-results --device cpu --epochs 18 --checkpoints
python -m research.ecallisto.analysis work/solar-results
python -m unittest research.ecallisto.test_solar
```

The transfer run downloads ImageNet weights for ResNet-18. You can set `TORCH_HOME` to a directory with enough free space for the weight cache. The benchmark writes `results.json`, per-image `predictions.csv`, and optional checkpoints. The analysis writes `analysis.json`. The per-model timing fields describe fitting and validation overhead in this run. The ResNet-18 figure also includes feature extraction, so the figures are unsuitable as a direct inference latency comparison.

### Audit an existing run

Run these commands against a directory containing `results.json`, `analysis.json`, and `predictions.csv`. The commands read the saved outputs and require no retraining or dataset download.

```sh
python -m research.ecallisto.audit work/solar-results
python -m research.ecallisto.diagnose work/solar-results --output work/solar-diagnostics.json
python -m unittest research.ecallisto.test_solar research.ecallisto.test_diagnostics
```

The audit recomputes every model's validation and test metrics and checks those exports for overlapping observation dates. The [reference diagnostics](reference-diagnostics.json) cover misclassified classes, stations with at least 15 held-out images, and the relationship between score thresholds and retained coverage. The thresholds describe the archived holdout and are exploratory. Choose a threshold on validation data for a new deployment.

To inspect one processed spectrogram using a checkpoint from your own run:

```sh
python -m research.ecallisto.predict cnn work/solar-results/cnn.pt sample.png
```

If the probability ensemble wins on validation, pass `ensemble` and `work/solar-results/analysis.json` to the same command. Keep its component checkpoints beside that analysis file.

## Run on Kaggle

The private GPU bundle embeds this directory's experiment code. With a verified Kaggle account and internet access enabled for the notebook:

```sh
python -m research.ecallisto.kaggle_bundle --owner YOUR_KAGGLE_USERNAME --output work/solar-kaggle
kaggle kernels push -p work/solar-kaggle --accelerator NvidiaTeslaT4
kaggle kernels status YOUR_KAGGLE_USERNAME/ecallisto-solar-burst-classification
kaggle kernels output YOUR_KAGGLE_USERNAME/ecallisto-solar-burst-classification -p work/solar-kaggle-results
```

The notebook environment needs NumPy, Pillow, scikit-learn, PyTorch, and torchvision. A first run fetches the checked archive and a ResNet checkpoint from public sources. The [Kaggle CLI kernel documentation](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) lists current accelerator permissions and output commands.

### Fine-tune on a GPU

The original transfer baseline trained a logistic classifier over frozen ResNet-18 features. The fine-tuning run trains the ImageNet-initialized backbone and a new three-class head together, using a lower learning rate for the backbone. EfficientNet-B0 also uses the existing mild training-only augmentation. Both use mixed precision on CUDA.

```sh
python -m research.ecallisto.kaggle_bundle --owner YOUR_KAGGLE_USERNAME --slug e-callisto-solar-finetuning --epochs 16 --models resnet18-finetuned efficientnet-b0-finetuned --output work/solar-finetune
kaggle kernels push -p work/solar-finetune --accelerator NvidiaTeslaT4
kaggle kernels output YOUR_KAGGLE_USERNAME/e-callisto-solar-finetuning -p work/solar-finetune-output
python -m research.ecallisto.compare_transfer work/solar-results work/solar-finetune-output/ecallisto-results --output work/solar-finetune-comparison.json
```

The comparison checks that both runs score identical filenames, labels, stations, and UTC dates. It uses validation macro F1 to select among a fixed set of single models and blends, then reports accuracy on the original test set. The paired interval resamples UTC days. This follow-up reuses the published holdout, so a fresh event or station holdout would be needed to confirm generalization.

The selected checkpoint runs on CPU without downloading the pretrained weights again.

```sh
python -m research.ecallisto.predict resnet18-finetuned work/solar-finetune-output/ecallisto-results/resnet18-finetuned.pt sample.png
```

## Interpretation

The labels apply to curated, processed spectrograms. Empty is the source's background class. Its sampling dates and station mix differ from those of the burst classes. Performance may change on uncropped FITS data, later solar activity, or unseen stations. A UTC-day split keeps same-day observations together while allowing the same station to appear in several partitions. Events across midnight can still span dates. The publisher used a different evaluation protocol, so its published scores are context for architecture choice.

For SIH, this is supplementary measured solar data. The required TSRD evidence is documented in the [official TSRD evaluation](../../docs/validation/tsrd/README.md). Use that audit for the TSRD claim and the solar result for the civilian classification claim.
