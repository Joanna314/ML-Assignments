"""Train A4codes and report its evaluation metrics."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict

import numpy as np
from sklearn.metrics import log_loss

import A4codes as a4


OOD_ACCURACY_TARGET = 0.10
OOD_ACCURACY_PENALTY = 0.40


def visualize_hog(path, title=None):
    """Show the resized input image beside its HOG image."""
    # Imported here so plotting libraries are only needed with the flag.
    import matplotlib.pyplot as plt
    from skimage import exposure
    from skimage.color import rgb2gray
    from skimage.feature import hog

    rgb = a4.load_rgb_image(path)
    _, hog_image = hog(
        rgb2gray(rgb),
        orientations=a4.HOG_ORIENTATIONS,
        pixels_per_cell=a4.HOG_PIXELS_PER_CELL,
        cells_per_block=a4.HOG_CELLS_PER_BLOCK,
        block_norm="L2-Hys",
        transform_sqrt=True,
        visualize=True,
    )
    figure, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(rgb)
    axes[0].set_title(title or "Input image")
    axes[1].imshow(exposure.rescale_intensity(hog_image), cmap="gray")
    axes[1].set_title("HOG visualization")
    for axis in axes:
        axis.axis("off")
    figure.tight_layout()
    plt.show()


def _classification_report(
    path: Path,
    model: a4.HOGClassifier,
    inspect_classes: tuple[str, ...] = (),
    visualize_misclassified: bool = False,
) -> tuple[Dict[str, object], np.ndarray]:
    image_paths, labels, class_to_idx = a4.load_labeled_id_dataset(path)
    if class_to_idx != model.class_to_idx:
        raise ValueError(
            f"Evaluation classes do not match training classes: {path}"
        )

    features = a4.extract_dataset_features(image_paths)
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    loss = float(
        log_loss(labels, probabilities, labels=model.classifier.classes_)
    )

    num_classes = len(class_to_idx)
    class_counts = np.bincount(labels, minlength=num_classes)
    class_correct = np.bincount(
        labels[predictions == labels], minlength=num_classes
    )
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)

    per_class_accuracy = {
        class_name: float(class_correct[class_index] / class_counts[class_index])
        for class_name, class_index in class_to_idx.items()
        if class_counts[class_index]
    }
    idx_to_class = {
        class_index: class_name
        for class_name, class_index in class_to_idx.items()
    }
    examples = {class_name: [] for class_name in inspect_classes}
    for class_name in inspect_classes:
        class_index = class_to_idx.get(class_name)
        if class_index is None:
            continue
        errors = np.flatnonzero(
            (labels == class_index) & (predictions != labels)
        )[:5]
        examples[class_name] = [
            {
                "path": str(image_paths[index]),
                "true_label": class_name,
                "predicted_label": idx_to_class[int(predictions[index])],
            }
            for index in errors
        ]

    if visualize_misclassified:
        error_indices = np.flatnonzero(predictions != labels)
        selected_errors = []
        errors_per_class = {}
        for index in error_indices:
            true_label = idx_to_class[int(labels[index])]
            if errors_per_class.get(true_label, 0) >= 2:
                continue
            errors_per_class[true_label] = (
                errors_per_class.get(true_label, 0) + 1
            )
            selected_errors.append(index)

        if selected_errors:
            print(
                f"Visualizing {len(selected_errors)} misclassified images "
                f"from {path} (up to 2 per true class)."
            )
            for index in selected_errors:
                visualize_hog(
                    image_paths[index],
                    title=(
                        f"True: {idx_to_class[int(labels[index])]}\n"
                        f"Predicted: "
                        f"{idx_to_class[int(predictions[index])]}"
                    ),
                )

    domain_predictions = model.predict_domain(features)
    report = {
        "class_counts": {
            class_name: int(class_counts[class_index])
            for class_name, class_index in class_to_idx.items()
        },
        "accuracy": float(np.mean(predictions == labels)),
        "cross_entropy": loss,
        "per_class_accuracy": per_class_accuracy,
        "confusion_matrix": {
            actual: {
                predicted: int(confusion[actual_index][predicted_index])
                for predicted, predicted_index in class_to_idx.items()
            }
            for actual, actual_index in class_to_idx.items()
        },
        "misclassified_examples": examples,
    }
    return report, domain_predictions


def _domain_metrics(
    id_predictions: np.ndarray, ood_predictions: np.ndarray
) -> Dict[str, float]:
    if len(id_predictions) == 0 or len(ood_predictions) == 0:
        raise ValueError("Both domain evaluation folders must contain images.")

    id_as_id = int(np.count_nonzero(id_predictions == 0))
    ood_as_ood = int(np.count_nonzero(ood_predictions == 1))
    return {
        "ID images classified as ID (%)": 100.0 * id_as_id / len(id_predictions),
        "ID images classified as OOD (%)": (
            100.0 * (len(id_predictions) - id_as_id) / len(id_predictions)
        ),
        "OOD images classified as ID (%)": (
            100.0 * (len(ood_predictions) - ood_as_ood) / len(ood_predictions)
        ),
        "OOD images classified as OOD (%)": (
            100.0 * ood_as_ood / len(ood_predictions)
        ),
    }


def _compute_score(in_accuracy: float, out_accuracy: float) -> float:
    return in_accuracy - OOD_ACCURACY_PENALTY * abs(
        out_accuracy - OOD_ACCURACY_TARGET
    )


def run_evaluation(
    data_root: Path,
    visualize_misclassified: bool = False,
) -> Dict[str, object]:
    total_start = time.perf_counter()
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

    training_start = time.perf_counter()
    model = a4.learn(str(in_train), str(out_train))
    training_time = time.perf_counter() - training_start

    evaluation_start = time.perf_counter()
    train_report, _ = _classification_report(
        in_train,
        model,
        inspect_classes=("Desk_Lamp", "Oven", "Radio"),
    )
    in_report, in_domain_predictions = _classification_report(
        in_eval,
        model,
        inspect_classes=("Desk_Lamp", "Oven", "Radio"),
        visualize_misclassified=visualize_misclassified,
    )
    out_report, out_domain_predictions = _classification_report(
        out_eval, model
    )
    in_accuracy = float(in_report["accuracy"])
    out_accuracy = float(out_report["accuracy"])
    ood_penalty = OOD_ACCURACY_PENALTY * abs(
        out_accuracy - OOD_ACCURACY_TARGET
    )
    overall_score = _compute_score(in_accuracy, out_accuracy)
    evaluation_time = time.perf_counter() - evaluation_start
    total_runtime = time.perf_counter() - total_start

    return {
        "training_time_seconds": training_time,
        "evaluation_time_seconds": evaluation_time,
        "total_runtime_seconds": total_runtime,
        "in_domain_train_deterministic_eval": train_report,
        "in_domain_eval": in_report,
        "out_domain_eval": out_report,
        "domain_gate": {
            "enabled": a4.USE_GATE,
            "ood_probability_threshold": model.domain_threshold,
            "maximum_id_false_gate_rate": a4.MAX_ID_FALSE_GATE_RATE,
            "training_oof_id_false_gate_rate": (
                model.domain_gate_training_fpr
            ),
            "training_oof_ood_detection_rate": (
                model.domain_gate_training_tpr
            ),
            "gated_class_prediction": "seeded random class",
            "gated_class_probabilities": "uniform",
        },
        "domain_detection": _domain_metrics(
            in_domain_predictions, out_domain_predictions
        ),
        "score_breakdown": {
            "id_accuracy_contribution": in_accuracy,
            "ood_accuracy": out_accuracy,
            "ood_accuracy_penalty": ood_penalty,
            "overall_score": overall_score,
        },
        "overall_score": overall_score,
    }


def main() -> None:
    default_data_root = Path(__file__).resolve().parent / "A4data"
    parser = argparse.ArgumentParser(
        description="Train A4codes and report its evaluation metrics."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=default_data_root,
        help=f"directory containing the four A4 splits (default: {default_data_root})",
    )
    parser.add_argument(
        "--visualize-misclassified",
        action="store_true",
        help=(
            "show individual input/HOG figures for up to 2 misclassified "
            "in-domain evaluation images per true class"
        ),
    )
    args = parser.parse_args()

    print(json.dumps(
        run_evaluation(
            args.data_root,
            visualize_misclassified=args.visualize_misclassified,
        ),
        indent=2,
    ))


if __name__ == "__main__":
    main()