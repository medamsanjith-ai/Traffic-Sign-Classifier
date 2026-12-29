import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import CLASS_NAMES, get_loaders
from model import TrafficSignCNN


@torch.no_grad()
def predict(model, loader, device):
    images, labels, preds, probs = [], [], [], []
    for x, y in loader:
        p = model(x.to(device)).softmax(1).cpu()
        images.append(x)
        labels.append(y)
        preds.append(p.argmax(1))
        probs.append(p)
    return torch.cat(images), torch.cat(labels), torch.cat(preds), torch.cat(probs)


def plot_confusion(y, pred, out):
    cm = confusion_matrix(y, pred, normalize="true")
    fig, ax = plt.subplots(figsize=(11, 10), dpi=150)
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(43), CLASS_NAMES, rotation=90, fontsize=7)
    ax.set_yticks(range(43), CLASS_NAMES, fontsize=7)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("True class")
    ax.set_title("Normalised confusion matrix on the GTSRB test set", loc="left")
    fig.colorbar(im, fraction=0.046, pad=0.02, label="Share of true class")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_per_class(y, pred, out):
    acc = np.array([(pred[y == c] == c).float().mean().item() * 100 for c in range(43)])
    order = np.argsort(acc)
    fig, ax = plt.subplots(figsize=(8, 10), dpi=150)
    ax.barh(range(43), acc[order], color="#257de0", height=0.7)
    ax.set_yticks(range(43), [CLASS_NAMES[i] for i in order], fontsize=7)
    ax.set_xlim(min(90, acc.min() - 2), 100.5)
    ax.set_xlabel("Test accuracy (%)")
    ax.set_title("Per-class test accuracy, lowest first", loc="left")
    ax.grid(axis="x", alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    for i, v in enumerate(acc[order]):
        ax.text(v + 0.1, i, f"{v:.1f}", va="center", fontsize=6, color="#666666")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_mistakes(images, y, pred, probs, mean, std, out, n=24):
    wrong = torch.where(pred != y)[0]
    wrong = wrong[probs[wrong].max(1).values.argsort(descending=True)][:n]
    m, s = torch.tensor(mean).view(3, 1, 1), torch.tensor(std).view(3, 1, 1)
    cols = 6
    rows = max(1, int(np.ceil(len(wrong) / cols)))
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 2, rows * 2.3), dpi=150)
    for ax in np.array(axes).ravel():
        ax.axis("off")
    for ax, i in zip(np.array(axes).ravel(), wrong):
        ax.imshow((images[i] * s + m).clamp(0, 1).permute(1, 2, 0))
        ax.set_title(f"True: {CLASS_NAMES[y[i]]}\nPred: {CLASS_NAMES[pred[i]]}", fontsize=6)
    fig.suptitle("Most confident mistakes on the test set", x=0.02, ha="left")
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load("checkpoints/best.pt", map_location=device)
    model = TrafficSignCNN().to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()

    loaders = get_loaders("data")
    images, y, pred, probs = predict(model, loaders["test"], device)

    top3 = (probs.topk(3, 1).indices == y[:, None]).any(1).float().mean().item()
    metrics = {
        "test_accuracy": (pred == y).float().mean().item(),
        "top3_accuracy": top3,
        "macro_f1": f1_score(y, pred, average="macro"),
        "errors": int((pred != y).sum()),
        "test_images": len(y),
    }
    print(json.dumps(metrics, indent=2))
    json.dump(metrics, open("results/metrics.json", "w"), indent=2)
    report = classification_report(y, pred, target_names=CLASS_NAMES, digits=4, zero_division=0)
    Path("results/classification_report.txt").write_text(report)

    plot_confusion(y, pred, "assets/confusion_matrix.png")
    plot_per_class(y, pred, "assets/per_class_accuracy.png")
    plot_mistakes(images, y, pred, probs, ckpt["mean"], ckpt["std"], "assets/misclassified.png")


if __name__ == "__main__":
    main()
