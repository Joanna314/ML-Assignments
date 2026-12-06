"""
COMP 3105A Assignment 4 - initial baseline implementation.

Approach:
  * A small CNN learns the 10 in-domain object classes.
  * A domain head learns to distinguish in-domain from out-of-domain images.
  * An out-domain uniformity loss encourages class predictions on OOD images
    to approach a uniform distribution.

Only the two training folders are used by learn(). Evaluation data is loaded
only by evaluation functions and is never used to update the model.
"""

from __future__ import annotations

import copy
import time
import random
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


# ----------------------------- Configuration -----------------------------

IMAGE_SIZE = 128
BATCH_SIZE = 64
EPOCHS = 15
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4

# Weights for the auxiliary objectives. These are starting values, not
# guaranteed optimal values; tune them using the assignment's evaluation data.
DOMAIN_WEIGHT = 0.2
UNIFORM_WEIGHT = 0.75

NUM_WORKERS = 2
SEED = 3105


def _set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _train_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.ColorJitter(
            brightness=0.15, contrast=0.15, saturation=0.10, hue=0.02
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


def _eval_transform():
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.485, 0.456, 0.406),
            std=(0.229, 0.224, 0.225),
        ),
    ])


class ImageFolderWithoutLabels(Dataset):
    """Loads images from class subfolders but deliberately discards labels."""

    def __init__(self, root: str, transform=None):
        self.dataset = datasets.ImageFolder(root=root, transform=transform)

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, _ = self.dataset[index]
        return image


def _make_shared_features() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 32, kernel_size=3, padding=1),
        nn.BatchNorm2d(32),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),

        nn.Conv2d(32, 64, kernel_size=3, padding=1),
        nn.BatchNorm2d(64),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


def _make_branch_features(pool_size: tuple[int, int]) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(64, 128, kernel_size=3, padding=1),
        nn.BatchNorm2d(128),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),

        nn.Conv2d(128, 192, kernel_size=3, padding=1),
        nn.BatchNorm2d(192),
        nn.ReLU(inplace=True),
        nn.AdaptiveAvgPool2d(pool_size),
    )


class SmallCNN(nn.Module):
    """Shared low-level features with independent class and domain branches."""

    def __init__(self, num_classes: int):
        super().__init__()

        self.shared_features = _make_shared_features()
        self.class_features = _make_branch_features((4, 4))
        self.domain_features = _make_branch_features((1, 1))
        self.domain_dropout = nn.Dropout(p=0.30)
        self.class_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192 * 4 * 4, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.30),
            nn.Linear(256, num_classes),
        )
        self.domain_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(192, 64),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.20),
            nn.Linear(64, 1),
        )

    def forward(self, images):
        shared = self.shared_features(images)
        class_representation = self.class_features(shared)
        domain_representation = self.domain_features(shared)
        domain_representation = self.domain_dropout(domain_representation)
        class_logits = self.class_head(class_representation)
        domain_logits = self.domain_head(domain_representation).squeeze(1)
        return class_logits, domain_logits


def _uniformity_loss(class_logits: torch.Tensor) -> torch.Tensor:
    """
    KL(U || P), where U is uniform over classes and P is the model output.
    Minimizing this encourages a uniform predicted class distribution.
    """
    log_probabilities = F.log_softmax(class_logits, dim=1)
    uniform_target = torch.full_like(
        log_probabilities, 1.0 / log_probabilities.shape[1]
    )
    return F.kl_div(
        log_probabilities, uniform_target, reduction="batchmean"
    )


def _cycle(loader):
    """Repeat a loader indefinitely, including when its dataset is smaller."""
    while True:
        for batch in loader:
            yield batch


def learn(path_to_in_domain: str, path_to_out_domain: str):
    """
    Train and return a classifier.

    Args:
        path_to_in_domain: labelled in-domain training folder.
        path_to_out_domain: unlabelled out-domain training folder.

    The out-domain folder labels are ignored. Folder names are used only by
    ImageFolder to enumerate images, not as target labels.
    """
    _set_seed()

    in_dataset = datasets.ImageFolder(
        root=path_to_in_domain, transform=_train_transform()
    )
    out_dataset = ImageFolderWithoutLabels(
        root=path_to_out_domain, transform=_train_transform()
    )

    if len(in_dataset.classes) < 2:
        raise ValueError("Expected at least two in-domain class folders.")
    if len(in_dataset) == 0 or len(out_dataset) == 0:
        raise ValueError("Both training folders must contain images.")

    device = _device()
    pin_memory = device.type == "cuda"

    in_loader = DataLoader(
        in_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False,
    )
    out_loader = DataLoader(
        out_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=pin_memory,
        drop_last=False,
    )

    model = SmallCNN(num_classes=len(in_dataset.classes)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )

    out_iterator = _cycle(out_loader)
    steps_per_epoch = len(in_loader)

    for _epoch in range(EPOCHS):
        model.train()
        epoch_loss_totals = torch.zeros(3, device=device)
        epoch_class_correct = torch.zeros((), dtype=torch.long, device=device)

        for in_images, in_labels in in_loader:
            out_images = next(out_iterator)

            in_images = in_images.to(device, non_blocking=True)
            in_labels = in_labels.to(device, non_blocking=True)
            out_images = out_images.to(device, non_blocking=True)

            # In-domain class prediction.
            in_class_logits, in_domain_logits = model(in_images)
            in_class_predictions = in_class_logits.argmax(dim=1)
            epoch_class_correct += (in_class_predictions == in_labels).sum()
            class_loss = F.cross_entropy(in_class_logits, in_labels)

            # Domain discrimination: ID=0, OOD=1.
            out_class_logits, out_domain_logits = model(out_images)
            in_domain_targets = torch.zeros_like(in_domain_logits)
            out_domain_targets = torch.ones_like(out_domain_logits)

            domain_loss = 0.5 * (
                F.binary_cross_entropy_with_logits(
                    in_domain_logits, in_domain_targets
                )
                + F.binary_cross_entropy_with_logits(
                    out_domain_logits, out_domain_targets
                )
            )

            # Discourage confident class predictions on OOD images.
            uniform_loss = _uniformity_loss(out_class_logits)

            loss = (
                class_loss
                + DOMAIN_WEIGHT * domain_loss
                + UNIFORM_WEIGHT * uniform_loss
            )

            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

            epoch_loss_totals += torch.stack((
                class_loss.detach(),
                domain_loss.detach(),
                uniform_loss.detach(),
            ))

        mean_class_loss, mean_domain_loss, mean_uniform_loss = (
            epoch_loss_totals / steps_per_epoch
        ).cpu().tolist()
        train_accuracy = epoch_class_correct.item() / len(in_dataset)
        print(
            f"Epoch {_epoch + 1}/{EPOCHS} - "
            f"Class: {mean_class_loss:.4f}, "
            f"Domain: {mean_domain_loss:.4f}, "
            f"Uniform: {mean_uniform_loss:.4f}, "
            f"Train accuracy: {train_accuracy:.2%}"
        )

    # Store the class mapping so the evaluation labels can be interpreted
    # consistently, and retain the model's device for inference.
    model.class_to_idx = copy.deepcopy(in_dataset.class_to_idx)
    model.device = device
    model.eval()
    return model


def compute_accuracy(path_to_eval_folder: str, model: nn.Module) -> float:
    """
    Compute folder-label accuracy for either domain.

    This function does not train, fine-tune, or adapt the model.
    """
    accuracy, _loss, _per_class_accuracy = _evaluate_classification(
        path_to_eval_folder, model
    )
    return accuracy


def compute_classification_metrics(
    path_to_eval_folder: str, model: nn.Module
) -> tuple[float, Dict[str, float]]:
    """
    Return mean cross-entropy and per-class accuracy for an evaluation folder.

    The result is ``(cross_entropy, accuracy_by_class)``. Class accuracies are
    fractions in [0, 1], keyed by folder name.
    """
    _accuracy, loss, per_class_accuracy = _evaluate_classification(
        path_to_eval_folder, model
    )
    return loss, per_class_accuracy


def _evaluate_classification(
    path_to_eval_folder: str, model: nn.Module
) -> tuple[float, float, Dict[str, float]]:
    eval_dataset = datasets.ImageFolder(
        root=path_to_eval_folder, transform=_eval_transform()
    )

    if len(eval_dataset) == 0:
        raise ValueError("Evaluation folder contains no images.")

    expected_mapping = getattr(model, "class_to_idx", None)
    if expected_mapping is not None:
        # ImageFolder sorts folder names. This check also catches a missing
        # or extra class folder instead of silently comparing wrong labels.
        if eval_dataset.class_to_idx != expected_mapping:
            raise ValueError(
                "Evaluation class folders do not match the training "
                "class folders or their class-index mapping."
            )

    device = getattr(model, "device", next(model.parameters()).device)
    loader = DataLoader(
        eval_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    model.eval()
    class_totals = torch.zeros(
        len(eval_dataset.classes), dtype=torch.long, device=device
    )
    class_correct = torch.zeros_like(class_totals)
    loss_total = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            class_logits, _ = model(images)
            predictions = class_logits.argmax(dim=1)

            loss_total += F.cross_entropy(
                class_logits, labels, reduction="sum"
            ).item()
            class_totals += torch.bincount(
                labels, minlength=len(eval_dataset.classes)
            )
            class_correct += torch.bincount(
                labels[predictions == labels],
                minlength=len(eval_dataset.classes),
            )

    total = class_totals.sum().item()
    accuracy_by_class = {
        class_name: correct_count / class_count
        for class_name, correct_count, class_count in zip(
            eval_dataset.classes,
            class_correct.cpu().tolist(),
            class_totals.cpu().tolist(),
        )
        if class_count
    }
    return class_correct.sum().item() / total, loss_total / total, accuracy_by_class


def _count_domain_predictions(
    path_to_eval_folder: str, model: nn.Module
) -> tuple[int, int]:
    """Count OOD and ID predictions in an evaluation folder."""
    eval_dataset = datasets.ImageFolder(
        root=path_to_eval_folder, transform=_eval_transform()
    )

    if len(eval_dataset) == 0:
        raise ValueError(
            f"Evaluation folder contains no images: {path_to_eval_folder}"
        )

    device = getattr(model, "device", next(model.parameters()).device)
    loader = DataLoader(
        eval_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )

    id_count = 0
    ood_count = 0
    model.eval()

    with torch.no_grad():
        for images, _labels in loader:
            images = images.to(device, non_blocking=True)
            _class_logits, domain_logits = model(images)
            domain_predictions = (torch.sigmoid(domain_logits) >= 0.5).long()

            id_count += (domain_predictions == 0).sum().item()
            ood_count += (domain_predictions == 1).sum().item()

    return id_count, ood_count


def compute_id_ood_metrics(
    path_to_id_eval_folder: str,
    path_to_ood_eval_folder: str,
    model: nn.Module,
) -> Dict[str, float]:
    """
    Calculate the percentage of ID and OOD images assigned to each domain.

    The domain head is trained with ID=0 and OOD=1, so a sigmoid probability
    of at least 0.5 is classified as OOD.
    """
    id_as_id, id_as_ood = _count_domain_predictions(
        path_to_id_eval_folder, model
    )
    ood_as_id, ood_as_ood = _count_domain_predictions(
        path_to_ood_eval_folder, model
    )

    id_total = id_as_id + id_as_ood
    ood_total = ood_as_id + ood_as_ood
    if id_total == 0:
        raise ValueError("ID evaluation folder contains no images.")
    if ood_total == 0:
        raise ValueError("OOD evaluation folder contains no images.")

    return {
        "ID images classified as ID (%)": 100.0 * id_as_id / id_total,
        "ID images classified as OOD (%)": 100.0 * id_as_ood / id_total,
        "OOD images classified as ID (%)": 100.0 * ood_as_id / ood_total,
        "OOD images classified as OOD (%)": 100.0 * ood_as_ood / ood_total,
    }
