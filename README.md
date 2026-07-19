# Lightweight Traffic Sign Classification with a CNN

This repository contains a compact PyTorch classifier for the 43 classes in
the German Traffic Sign Recognition Benchmark (GTSRB). The model has 37,563
trainable parameters and operates on 48 x 48 RGB images.

## Verified test results

The five included checkpoints were evaluated separately on all 12,630 official
test images. Their mean is not an ensemble result.

| Checkpoint | Accuracy |
|---|---:|
| checkpoint 01 | 96.37% |
| checkpoint 02 | 94.45% |
| checkpoint 03 | 94.67% |
| checkpoint 04 | 95.51% |
| checkpoint 05 | 95.11% |
| **Mean** | **95.22%** |
| **Standard deviation** | **0.68 percentage points** |

The included checkpoints were produced by an earlier image-level fold
workflow. The current training code uses track-aware grouped folds, preventing
frames from one physical sign from appearing in both training and validation.
The old validation score is intentionally not reported; the independent test
result above is the primary metric.

## Preprocessing

```text
training:   brightness/contrast jitter -> Resize(48, 48) -> ToTensor
validation:                              Resize(48, 48) -> ToTensor
test:                                    Resize(48, 48) -> ToTensor
```

The checkpoints were trained on tensors in `[0, 1]`. No test-only Normalize is
applied because it would create a train/test distribution mismatch.

## Installation

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Download GTSRB from the [official benchmark](https://benchmark.ini.rub.de/index.html)
or [Zenodo archive](https://zenodo.org/doi/10.5281/zenodo.11526387), then use:

```text
data/training/GTSRB/Final_Training/Images/00000/*.ppm
...
data/training/GTSRB/Final_Training/Images/00042/*.ppm
data/test_dataset/GTSRB/Final_Test/Images/*.ppm
data/GTSRB_Test_GT.csv
```

## Evaluate

```powershell
.\.venv\Scripts\python.exe -m src.evaluate
```

## Train with track-aware folds

```powershell
.\.venv\Scripts\python.exe -m src.train
```

Each run uses a new timestamped directory under `runs/`. A manually specified
output directory must be empty, preventing new and stale checkpoints from being
mixed.

## Tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

## Report

The public report follows the structure of the original technical report while
removing personal information and replacing unsupported results:

- [`docs/report.pdf`](docs/report.pdf)
- [`docs/REPORT.md`](docs/REPORT.md)

Rebuild it with:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-docs.txt
.\.venv\Scripts\python.exe scripts\build_report.py
```

## Limitations

- This project classifies cropped signs; it does not detect signs in road scenes.
- It is a lightweight baseline rather than a state-of-the-art GTSRB model.
- New cross-validation results must be generated with the current track-aware split.

## Reference

J. Stallkamp, M. Schlipsing, J. Salmen, and C. Igel, "The German
Traffic Sign Recognition Benchmark: A multi-class classification competition,"
IJCNN, 2011. DOI: 10.1109/IJCNN.2011.6033395.

Code is released under the [MIT License](LICENSE). Dataset files are not
redistributed and remain subject to their original terms.

