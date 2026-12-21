# -*- coding: utf-8 -*-
"""Run plant disease prediction on a single leaf image.

Maintainer: Ekramul
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Predict plant disease class for a leaf image."
    )
    parser.add_argument(
        "image",
        type=Path,
        help="Path to the input leaf image.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=Path("outputs/plant_disease_model.keras"),
        help="Path to the trained Keras model (default: outputs/plant_disease_model.keras).",
    )
    parser.add_argument(
        "--labels",
        type=Path,
        default=Path("outputs/class_names.json"),
        help="Path to class_names.json saved during training (default: outputs/class_names.json).",
    )
    parser.add_argument(
        "--img-size",
        type=int,
        default=None,
        help="Square image size expected by the model (auto-detected if omitted).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Number of top predictions to display (default: 3).",
    )
    return parser.parse_args(argv)


def preprocess_image(image_path: Path, img_size: int) -> np.ndarray:
    import cv2

    if not image_path.is_file():
        raise FileNotFoundError(f"Image file not found: {image_path}")

    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image file: {image_path}")

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (img_size, img_size))
    array = image.astype(np.float32) / 255.0
    return np.expand_dims(array, axis=0)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if not args.model.is_file():
        raise FileNotFoundError(f"Model file not found: {args.model}")
    if not args.labels.is_file():
        raise FileNotFoundError(f"Labels file not found: {args.labels}")
    if args.img_size is not None and args.img_size < 32:
        raise ValueError("--img-size must be >= 32.")
    if args.top_k < 1:
        raise ValueError("--top-k must be >= 1.")

    with args.labels.open("r", encoding="utf-8") as f:
        class_names: list[str] = json.load(f)

    from tensorflow.keras import backend as K
    from tensorflow.keras.models import load_model

    model = load_model(str(args.model))

    if args.img_size is None:
        input_shape = model.input_shape
        if isinstance(input_shape, list):
            input_shape = input_shape[0]
        if K.image_data_format() == "channels_first":
            img_size = int(input_shape[2])
        else:
            img_size = int(input_shape[1])
    else:
        img_size = args.img_size

    batch = preprocess_image(args.image, img_size)

    if K.image_data_format() == "channels_first":
        batch = np.transpose(batch, (0, 3, 1, 2))

    probabilities = model.predict(batch, verbose=0)[0]

    top_k = min(args.top_k, len(class_names))
    top_indices = np.argsort(probabilities)[::-1][:top_k]

    print(f"Image: {args.image}")
    print("Top predictions:")
    for rank, idx in enumerate(top_indices, start=1):
        confidence = float(probabilities[idx]) * 100.0
        print(f"  {rank}. {class_names[idx]} ({confidence:.2f}%)")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (FileNotFoundError, ValueError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
