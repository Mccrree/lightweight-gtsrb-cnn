"""Train the lightweight CNN with track-aware stratified folds."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import random
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW
from .data import grouped_kfold_loaders
from .model import CNN

ROOT = Path(__file__).resolve().parent.parent


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def train_epoch(model, loader, loss_fn, optimizer, device):
    model.train(); loss_sum = 0.0; count = 0
    for images, labels in loader:
        images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        loss = loss_fn(model(images), labels)
        loss.backward(); optimizer.step()
        loss_sum += loss.item() * labels.size(0); count += labels.size(0)
    return loss_sum / max(1, count)


def accuracy(model, loader, device):
    model.eval(); correct = total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            correct += (model(images).argmax(1) == labels).sum().item(); total += labels.size(0)
    return correct / max(1, total)


def arguments():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train-dir", type=Path, default=ROOT / "data/training/GTSRB/Final_Training/Images")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--fold-count", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=2e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=666)
    return parser.parse_args()


def main():
    args = arguments(); seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    output = args.output_dir or ROOT / "runs" / f"run_{datetime.now():%Y%m%d_%H%M%S}"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Refusing to mix checkpoints in {output}")
    output.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy(); config.update(train_dir=str(args.train_dir), output_dir=str(output), device=str(device))
    (output / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    print(f"device: {device}")
    metrics = []
    folds = grouped_kfold_loaders(args.train_dir, args.batch_size, args.fold_count,
                                  args.seed, args.num_workers, device.type == "cuda")
    for fold, train_loader, val_loader, classes, split in folds:
        print(f"\n===== Fold {fold}/{args.fold_count} =====\nsplit: {split}")
        model = CNN(class_count=classes).to(device)
        loss_fn = nn.CrossEntropyLoss()
        optimizer = AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
        best, best_epoch = -1.0, 0
        checkpoint = output / f"fold_{fold}_best.pth"
        history = []
        for epoch in range(1, args.epochs + 1):
            loss = train_epoch(model, train_loader, loss_fn, optimizer, device)
            val_acc = accuracy(model, val_loader, device)
            history.append({"epoch": epoch, "train_loss": loss, "validation_accuracy": val_acc})
            print(f"Epoch {epoch:02d} | loss={loss:.4f} | val_accuracy={val_acc:.4f}")
            if val_acc > best:
                best, best_epoch = val_acc, epoch
                torch.save({"model_state_dict": model.state_dict(), "fold": fold,
                            "epoch": epoch, "validation_accuracy": val_acc}, checkpoint)
        metrics.append({"fold": fold, "best_epoch": best_epoch,
                        "best_validation_accuracy": best, "split": split,
                        "checkpoint": checkpoint.name, "epochs": history})
    values = [item["best_validation_accuracy"] for item in metrics]
    summary = {"folds": metrics, "mean_best_validation_accuracy": float(np.mean(values)),
               "std_best_validation_accuracy": float(np.std(values))}
    (output / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"artifacts: {output}")


if __name__ == "__main__": main()

