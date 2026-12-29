# Traffic Sign Classifier (GTSRB, PyTorch CNN)

A convolutional neural network trained from scratch in PyTorch on the
[German Traffic Sign Recognition Benchmark](https://benchmark.ini.rub.de/gtsrb_news.html)
(43 classes, 39,209 training images, 12,630 test images).

## Results

| Metric | Value |
|---|---|
| Test accuracy | RESULT_ACC |
| Top-3 test accuracy | RESULT_TOP3 |
| Macro F1 | RESULT_F1 |
| Misclassified test images | RESULT_ERRORS |
| Parameters | 1.48M |

### Training and validation loss

![Loss curves](assets/loss_curves.png)

### Training and validation accuracy

![Accuracy curves](assets/accuracy_curves.png)

### Confusion matrix (test set)

![Confusion matrix](assets/confusion_matrix.png)

### Per-class accuracy (test set)

![Per-class accuracy](assets/per_class_accuracy.png)

### Most confident mistakes

![Misclassified examples](assets/misclassified.png)

## Approach

**Data**
- Images resized to 48x48 and cached once as a `uint8` tensor, so training reads from memory.
- Validation split is made by *track*, not by image. GTSRB stores ~30 consecutive frames of the
  same physical sign; a random split leaks near-duplicates into validation and inflates the score.
- Augmentation: small rotations, shifts, zoom and shear, plus brightness/contrast jitter.
  No horizontal flips, since flipping turns "Keep left" into "Keep right".

**Model** (`src/model.py`)

| Stage | Layers | Output |
|---|---|---|
| Block 1 | 2 x (Conv 3x3, BatchNorm, ReLU), MaxPool, Dropout 0.1 | 32 x 24 x 24 |
| Block 2 | 2 x (Conv 3x3, BatchNorm, ReLU), MaxPool, Dropout 0.2 | 64 x 12 x 12 |
| Block 3 | 2 x (Conv 3x3, BatchNorm, ReLU), MaxPool, Dropout 0.3 | 128 x 6 x 6 |
| Head | Flatten, Linear 4608 to 256, BatchNorm, ReLU, Dropout 0.5, Linear 256 to 43 | 43 |

**Training** (`src/train.py`)
- Loss: cross-entropy with label smoothing 0.1
- Optimizer: AdamW (weight decay 5e-4) with a one-cycle learning-rate schedule (max 3e-3)
- 25 epochs, batch size 128; the checkpoint with the best validation accuracy is kept

## Project structure

```
src/
  data.py       download, caching, track-based split, Dataset and DataLoaders
  model.py      CNN architecture
  train.py      training loop and loss/accuracy curves
  evaluate.py   test metrics, confusion matrix, per-class accuracy, mistakes
assets/         plots embedded above
results/        history.json, metrics.json, classification_report.txt
```

## How to run

```bash
git clone <this-repo-url>
cd gtsrb-traffic-sign-classifier
pip install -r requirements.txt
python src/train.py
python src/evaluate.py
```

The dataset downloads automatically on the first run (about 300 MB).
Training takes a few minutes on a GPU (for example a free Google Colab T4) and roughly an hour on a laptop CPU.
