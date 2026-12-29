import argparse
import json
import time
from pathlib import Path

import matplotlib
import torch
import torch.nn as nn

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from data import get_loaders
from model import TrafficSignCNN

TRAIN_COLOR = "#257de0"
VAL_COLOR = "#f47230"


def run_epoch(model, loader, criterion, device, optimizer=None, scheduler=None):
    training = optimizer is not None
    model.train(training)
    total_loss, correct, count = 0.0, 0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                scheduler.step()
            total_loss += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            count += len(y)
    return total_loss / count, correct / count


def plot_curves(history, out_dir):
    epochs = range(1, len(history["train_loss"]) + 1)
    for metric, ylabel, fname in [("loss", "Cross-entropy loss", "loss_curves.png"),
                                  ("acc", "Accuracy (%)", "accuracy_curves.png")]:
        scale = 100 if metric == "acc" else 1
        fig, ax = plt.subplots(figsize=(7, 4.2), dpi=150)
        ax.plot(epochs, [v * scale for v in history[f"train_{metric}"]], color=TRAIN_COLOR, lw=2, label="Train")
        ax.plot(epochs, [v * scale for v in history[f"val_{metric}"]], color=VAL_COLOR, lw=2, label="Validation")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel(ylabel)
        ax.set_title(f"Training vs validation {'loss' if metric == 'loss' else 'accuracy'} per epoch", loc="left")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False)
        fig.tight_layout()
        fig.savefig(out_dir / fname)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()

    torch.manual_seed(42)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    Path("checkpoints").mkdir(exist_ok=True)
    Path("results").mkdir(exist_ok=True)
    assets = Path("assets")
    assets.mkdir(exist_ok=True)

    loaders = get_loaders(args.data, args.batch_size, args.workers)
    model = TrafficSignCNN().to(device)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, epochs=args.epochs, steps_per_epoch=len(loaders["train"])
    )

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        tr_loss, tr_acc = run_epoch(model, loaders["train"], criterion, device, optimizer, scheduler)
        va_loss, va_acc = run_epoch(model, loaders["val"], criterion, device)
        for k, v in zip(history, [tr_loss, va_loss, tr_acc, va_acc]):
            history[k].append(v)
        if va_acc > best_acc:
            best_acc = va_acc
            torch.save({"model": model.state_dict(), "mean": loaders["mean"], "std": loaders["std"]},
                       "checkpoints/best.pt")
        print(f"Epoch {epoch:02d} | train loss {tr_loss:.4f} acc {tr_acc:.4f} | "
              f"val loss {va_loss:.4f} acc {va_acc:.4f} | {time.time() - start:.0f}s")

    json.dump(history, open("results/history.json", "w"), indent=2)
    plot_curves(history, assets)
    print(f"Best validation accuracy: {best_acc:.4f}")


if __name__ == "__main__":
    main()
