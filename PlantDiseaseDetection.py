# -*- coding: utf-8 -*-
"""Plant Disease Detection using a Convolutional Neural Network (CNN).

Maintainer: Ekramul
Based on: https://github.com/sumanismcse/Plant-Disease-Identification-using-CNN

Trains a CNN classifier on the PlantVillage dataset (or any folder-per-class
image dataset) using modern TensorFlow / Keras APIs, saves the trained model
and class labels, and exports training accuracy/loss plots.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png")
DEFAULT_CANDIDATE_DIRS = (
    Path("data/plantvillage"),
    Path("plantvillage"),
    Path("../input/plantvillage"),
)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a CNN model for plant disease detection."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Path to the PlantVillage dataset root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to save model, class labels, and plots (default: outputs).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=25,
        help="Number of training epochs (default: 25).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Training batch size (default: 32).",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-3,
        help="Initial Adam learning rate (default: 1e-3).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=128,
        help="Square image size (width and height) in pixels (default: 128).",
    )
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=200,
        help="Maximum images to load per class; 0 loads all images (default: 200).",
    )
    parser.add_argument(
        "--test-size",
        type=float,
        default=0.2,
        help="Fraction of dataset reserved for validation/testing (default: 0.2).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset splitting (default: 42).",
    )
    parser.add_argument(
        "--show-plots",
        action="store_true",
        help="Display matplotlib training curves interactively after saving.",
    )
    return parser.parse_args(argv)


def resolve_data_dir(data_dir: Path | None) -> Path:
    if data_dir is not None:
        if not data_dir.is_dir():
            raise FileNotFoundError(
                f"Dataset directory does not exist: {data_dir}\n"
                "Download the PlantVillage dataset from Kaggle and pass it via --data-dir."
            )
        return data_dir

    for candidate in DEFAULT_CANDIDATE_DIRS:
        if candidate.is_dir():
            return candidate

    checked = ", ".join(str(p) for p in DEFAULT_CANDIDATE_DIRS)
    raise FileNotFoundError(
        f"Could not find dataset directory. Checked: {checked}\n"
        "Download the PlantVillage dataset from Kaggle and pass its path with --data-dir."
    )


def _list_images(directory: Path) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(
        entry
        for entry in directory.iterdir()
        if entry.is_file()
        and not entry.name.startswith(".")
        and entry.suffix.lower() in SUPPORTED_EXTENSIONS
    )


def _list_subdirs(directory: Path) -> list[Path]:
    return sorted(
        entry
        for entry in directory.iterdir()
        if entry.is_dir() and not entry.name.startswith(".")
    )


def discover_class_directories(root_dir: Path) -> list[tuple[str, Path]]:
    """Discover (class_name, directory_path) pairs from 1-level or 2-level layouts."""
    direct_subdirs = _list_subdirs(root_dir)
    direct_class_dirs = [
        (subdir.name, subdir) for subdir in direct_subdirs if _list_images(subdir)
    ]
    if direct_class_dirs:
        return direct_class_dirs

    nested_entries: list[tuple[str, str, Path]] = []
    for parent in direct_subdirs:
        for child in _list_subdirs(parent):
            if _list_images(child):
                nested_entries.append((parent.name, child.name, child))

    if not nested_entries:
        return []

    child_counts = Counter(child_name for _, child_name, _ in nested_entries)
    resolved: list[tuple[str, Path]] = []
    for parent_name, child_name, child_path in nested_entries:
        label = (
            f"{parent_name}__{child_name}"
            if child_counts[child_name] > 1
            else child_name
        )
        resolved.append((label, child_path))

    return sorted(resolved, key=lambda item: item[0])


def convert_image_to_array(image_path: Path, image_size: tuple[int, int]) -> np.ndarray | None:
    import cv2

    image = cv2.imread(str(image_path))
    if image is None:
        return None
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, image_size)
    return image.astype(np.float32)


def load_dataset(
    data_dir: Path,
    image_size: tuple[int, int],
    max_per_class: int = 200,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    print(f"[INFO] Scanning dataset at: {data_dir}")
    class_dirs = discover_class_directories(data_dir)
    if len(class_dirs) < 2:
        raise ValueError(
            f"Found {len(class_dirs)} class folder(s) with supported images in {data_dir}. "
            "At least 2 classes are required for classification."
        )

    class_names = [name for name, _ in class_dirs]
    image_list: list[np.ndarray] = []
    label_indices: list[int] = []
    skipped = 0

    for class_idx, (class_name, class_path) in enumerate(class_dirs):
        print(f"[INFO] Processing {class_name} ...")
        image_paths = _list_images(class_path)
        if max_per_class > 0:
            image_paths = image_paths[:max_per_class]

        for image_path in image_paths:
            image_array = convert_image_to_array(image_path, image_size)
            if image_array is None or image_array.size == 0:
                skipped += 1
                continue
            image_list.append(image_array)
            label_indices.append(class_idx)

    if not image_list:
        raise ValueError(f"No readable images were loaded from {data_dir}.")

    if skipped:
        print(f"[WARN] Skipped {skipped} unreadable image file(s).")

    images = np.asarray(image_list, dtype=np.float32) / 255.0
    labels = np.asarray(label_indices, dtype=np.int32)
    print(f"[INFO] Loaded {len(images)} images across {len(class_names)} classes.")
    return images, labels, class_names


def build_model(
    input_shape: tuple[int, int, int],
    n_classes: int,
    learning_rate: float,
    chan_dim: int = -1,
):
    from tensorflow.keras import Input, Sequential
    from tensorflow.keras.layers import (
        Activation,
        BatchNormalization,
        Conv2D,
        Dense,
        Dropout,
        GlobalAveragePooling2D,
        MaxPooling2D,
        RandomFlip,
        RandomRotation,
        RandomTranslation,
        RandomZoom,
    )
    from tensorflow.keras.optimizers import Adam

    model = Sequential(
        [
            Input(shape=input_shape),
            RandomFlip("horizontal"),
            RandomRotation(0.07),
            RandomTranslation(0.1, 0.1),
            RandomZoom(0.2),
            Conv2D(32, (3, 3), padding="same"),
            Activation("relu"),
            BatchNormalization(axis=chan_dim, momentum=0.95),
            MaxPooling2D(pool_size=(3, 3)),
            Dropout(0.25),
            Conv2D(64, (3, 3), padding="same"),
            Activation("relu"),
            BatchNormalization(axis=chan_dim, momentum=0.95),
            Conv2D(64, (3, 3), padding="same"),
            Activation("relu"),
            BatchNormalization(axis=chan_dim, momentum=0.95),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            Conv2D(128, (3, 3), padding="same"),
            Activation("relu"),
            BatchNormalization(axis=chan_dim, momentum=0.95),
            Conv2D(128, (3, 3), padding="same"),
            Activation("relu"),
            BatchNormalization(axis=chan_dim, momentum=0.95),
            MaxPooling2D(pool_size=(2, 2)),
            Dropout(0.25),
            GlobalAveragePooling2D(),
            Dense(256),
            Activation("relu"),
            BatchNormalization(momentum=0.95),
            Dropout(0.5),
            Dense(n_classes),
            Activation("softmax"),
        ]
    )

    optimizer = Adam(learning_rate=learning_rate)
    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizer,
        metrics=["accuracy"],
    )
    return model


def save_training_plots(history, output_path: Path, show_plots: bool = False) -> None:
    import matplotlib

    if not show_plots:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.plot(epochs_range, acc, "b", label="Training accuracy")
    if val_acc:
        ax1.plot(epochs_range, val_acc, "r", label="Validation accuracy")
    ax1.set_title("Training and Validation Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()

    ax2.plot(epochs_range, loss, "b", label="Training loss")
    if val_loss:
        ax2.plot(epochs_range, val_loss, "r", label="Validation loss")
    ax2.set_title("Training and Validation Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    print(f"[INFO] Saved training curves to: {output_path}")

    if show_plots:
        plt.show()
    else:
        plt.close(fig)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args.epochs < 1:
        raise ValueError("--epochs must be >= 1.")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be >= 1.")
    if args.img_size < 32:
        raise ValueError("--img-size must be >= 32.")
    if not 0.0 < args.test_size < 1.0:
        raise ValueError("--test-size must be strictly between 0 and 1.")

    data_dir = resolve_data_dir(args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    image_size = (args.img_size, args.img_size)
    images, label_indices, class_names = load_dataset(
        data_dir=data_dir,
        image_size=image_size,
        max_per_class=args.max_per_class,
    )

    from sklearn.model_selection import train_test_split
    from tensorflow.keras import backend as K
    from tensorflow.keras.callbacks import (
        EarlyStopping,
        ModelCheckpoint,
        ReduceLROnPlateau,
    )
    from tensorflow.keras.utils import to_categorical

    n_classes = len(class_names)
    print(f"[INFO] Classes ({n_classes}): {class_names}")

    class_names_path = args.output_dir / "class_names.json"
    with class_names_path.open("w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    print(f"[INFO] Saved class names to: {class_names_path}")

    if K.image_data_format() == "channels_first":
        images = np.transpose(images, (0, 3, 1, 2))
        input_shape = (3, args.img_size, args.img_size)
        chan_dim = 1
    else:
        input_shape = (args.img_size, args.img_size, 3)
        chan_dim = -1

    counts = Counter(label_indices.tolist())
    stratify_labels = label_indices if min(counts.values()) >= 2 else None
    if stratify_labels is None:
        print("[WARN] Some classes have fewer than 2 images; disabling stratified split.")

    print("[INFO] Splitting data into train and validation sets...")
    x_train, x_test, y_train_idx, y_test_idx = train_test_split(
        images,
        label_indices,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=stratify_labels,
    )

    y_train = to_categorical(y_train_idx, num_classes=n_classes)
    y_test = to_categorical(y_test_idx, num_classes=n_classes)

    model = build_model(
        input_shape=input_shape,
        n_classes=n_classes,
        learning_rate=args.learning_rate,
        chan_dim=chan_dim,
    )

    best_model_path = args.output_dir / "best_model.keras"
    callbacks = [
        ModelCheckpoint(
            filepath=str(best_model_path),
            monitor="val_accuracy",
            mode="max",
            save_best_only=True,
            verbose=1,
        ),
        ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=3,
            min_lr=1e-6,
            verbose=1,
        ),
        EarlyStopping(
            monitor="val_loss",
            patience=6,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print("[INFO] Training network...")
    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_test, y_test),
        batch_size=args.batch_size,
        epochs=args.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    save_training_plots(
        history,
        output_path=args.output_dir / "training_metrics.png",
        show_plots=args.show_plots,
    )

    print("[INFO] Evaluating model...")
    scores = model.evaluate(x_test, y_test, verbose=0)
    print(f"[INFO] Test Loss: {scores[0]:.4f}")
    print(f"[INFO] Test Accuracy: {scores[1] * 100:.2f}%")

    model_path = args.output_dir / "plant_disease_model.keras"
    model.save(str(model_path))
    print(f"[INFO] Saved model to: {model_path}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
