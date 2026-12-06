"""Train the A4 model and print its classification and domain metrics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets

from A4codes import (
    BATCH_SIZE,
    NUM_WORKERS,
    _eval_transform,
    compute_id_ood_metrics,
    learn,
)

OOD_ACCURACY_TARGET = 0.10
OOD_ACCURACY_PENALTY = 0.40


def _classification_report(
    path: Path,
    model,
    inspect_classes: tuple[str, ...] = (),
) -> Dict[str, object]:
    dataset = datasets.ImageFolder(
        root=str(path), transform=_eval_transform()
    )
    if len(dataset) == 0:
        raise ValueError(f"Evaluation folder contains no images: {path}")

    expected_mapping = getattr(model, "class_to_idx", None)
    if expected_mapping is not None and dataset.class_to_idx != expected_mapping:
        raise ValueError(
            f"Class folders or index mapping do not match training: {path}"
        )

    device = getattr(model, "device", next(model.parameters()).device)
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )
    num_classes = len(dataset.classes)
    class_counts = [0] * num_classes
    class_correct = [0] * num_classes
    confusion = [[0] * num_classes for _ in range(num_classes)]
    examples = {class_name: [] for class_name in inspect_classes}
    loss_total = 0.0
    processed = 0

    model.eval()
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            class_logits, _ = model(images)
            predictions = class_logits.argmax(dim=1)
            loss_total += F.cross_entropy(
                class_logits, labels, reduction="sum"
            ).item()

            label_values = labels.cpu().tolist()
            prediction_values = predictions.cpu().tolist()
            for offset, (actual, predicted) in enumerate(
                zip(label_values, prediction_values)
            ):
                class_counts[actual] += 1
                confusion[actual][predicted] += 1
                if actual == predicted:
                    class_correct[actual] += 1
                else:
                    class_name = dataset.classes[actual]
                    if (
                        class_name in examples
                        and len(examples[class_name]) < 5
                    ):
                        examples[class_name].append({
                            "path": dataset.samples[processed + offset][0],
                            "true_label": class_name,
                            "predicted_label": dataset.classes[predicted],
                        })
            processed += len(label_values)

    per_class_accuracy = {
        class_name: correct / count
        for class_name, correct, count in zip(
            dataset.classes, class_correct, class_counts
        )
        if count
    }
    return {
        "class_to_idx": dataset.class_to_idx,
        "class_counts": dict(zip(dataset.classes, class_counts)),
        "accuracy": sum(class_correct) / processed,
        "cross_entropy": loss_total / processed,
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": {
            actual: dict(zip(dataset.classes, row))
            for actual, row in zip(dataset.classes, confusion)
        },
        "misclassified_examples": examples,
    }


def _compute_score(in_accuracy: float, out_accuracy: float) -> float:
    return in_accuracy - OOD_ACCURACY_PENALTY * abs(
        out_accuracy - OOD_ACCURACY_TARGET
    )


def run_evaluation(data_root: Path) -> Dict[str, object]:
    in_train = data_root / "in-domain-train"
    out_train = data_root / "out-domain-train"
    in_eval = data_root / "in-domain-eval"
    out_eval = data_root / "out-domain-eval"
    required_dirs = (in_train, out_train, in_eval, out_eval)
    missing_dirs = [str(path) for path in required_dirs if not path.is_dir()]
    if missing_dirs:
        raise FileNotFoundError(
            "Missing required A4 data directories: " + ", ".join(missing_dirs)
        )

    start = time.perf_counter()
    model = learn(str(in_train), str(out_train))
    training_time = time.perf_counter() - start
    in_domain_eval = _classification_report(
        in_eval,
        model,
        inspect_classes=("Desk_Lamp", "Oven", "Radio"),
    )
    out_domain_eval = _classification_report(out_eval, model)
    overall_score = _compute_score(
        float(in_domain_eval["accuracy"]),
        float(out_domain_eval["accuracy"]),
    )

    return {
        "training_time_seconds": training_time,
        "in_domain_train_deterministic_eval": _classification_report(
            in_train,
            model,
            inspect_classes=("Desk_Lamp", "Oven", "Radio"),
        ),
        "in_domain_eval": in_domain_eval,
        "out_domain_eval": out_domain_eval,
        "domain_detection": compute_id_ood_metrics(
            str(in_eval), str(out_eval), model
        ),
        "overall_score": overall_score,
    }


def main() -> None:
    default_data_root = Path(__file__).resolve().parent / "A4data"
    parser = argparse.ArgumentParser(
        description="Train the A4 model and report its evaluation metrics."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_data_root,
        help=f"directory containing the four A4 splits (default: {default_data_root})",
    )
    args = parser.parse_args()

    metrics = run_evaluation(args.data_root)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
