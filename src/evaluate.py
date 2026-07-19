"""Evaluate separate checkpoints on the official independent test set."""

import argparse
import json
import math
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from .data import GTSRBTestDataset
from .model import CNN

ROOT = Path(__file__).resolve().parent.parent


def state_dict(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return payload["model_state_dict"] if "model_state_dict" in payload else payload


def evaluate(model, loader, device, classes=43):
    model.eval(); correct = total = 0
    class_correct = torch.zeros(classes, dtype=torch.long)
    class_total = torch.zeros(classes, dtype=torch.long)
    with torch.inference_mode():
        for images, labels, _ in loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            predictions = model(images).argmax(1); matches = predictions.eq(labels)
            correct += matches.sum().item(); total += labels.numel()
            cpu_labels, cpu_matches = labels.cpu(), matches.cpu()
            class_total += torch.bincount(cpu_labels, minlength=classes)
            class_correct += torch.bincount(cpu_labels[cpu_matches], minlength=classes)
    per_class = [{"class_id": i, "correct": class_correct[i].item(), "total": class_total[i].item(),
                  "accuracy": class_correct[i].item() / class_total[i].item() if class_total[i] else None}
                 for i in range(classes)]
    return correct / max(1, total), per_class


def arguments():
    parser = argparse.ArgumentParser(description="Evaluate separate checkpoints; not an ensemble")
    parser.add_argument("--test-dir", type=Path, default=ROOT / "data/test_dataset/GTSRB/Final_Test/Images")
    parser.add_argument("--labels-csv", type=Path, default=ROOT / "data/GTSRB_Test_GT.csv")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "checkpoints/pretrained")
    parser.add_argument("--expected-checkpoints", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--per-class", action="store_true")
    parser.add_argument("--output-json", type=Path)
    return parser.parse_args()


def main():
    args = arguments(); device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoints = sorted(args.checkpoint_dir.glob("*.pth"))
    if len(checkpoints) != args.expected_checkpoints:
        raise RuntimeError(f"Expected {args.expected_checkpoints} checkpoints, found {len(checkpoints)}")
    dataset = GTSRBTestDataset(args.test_dir, args.labels_csv)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=device.type == "cuda",
                        persistent_workers=args.num_workers > 0)
    print(f"device: {device}\ntest images: {len(dataset)}")
    results = []
    for path in checkpoints:
        model = CNN().to(device); model.load_state_dict(state_dict(path))
        acc, per_class = evaluate(model, loader, device)
        print(f"{path.name}: {acc:.4f}")
        item = {"checkpoint": path.name, "accuracy": acc}
        if args.per_class: item["per_class"] = per_class
        results.append(item)
    values = [item["accuracy"] for item in results]
    mean = sum(values) / len(values)
    std = math.sqrt(sum((value - mean) ** 2 for value in values) / len(values))
    summary = {"evaluation": "separate checkpoints; no ensemble", "test_images": len(dataset),
               "results": results, "mean_accuracy": mean, "std_accuracy": std}
    print(f"\nmean accuracy: {mean:.4f}\nstandard deviation: {std:.4f}")
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__": main()

