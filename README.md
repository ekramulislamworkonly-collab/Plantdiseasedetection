# Plant Disease Identification using CNN

**Maintainer / Owner:** Ekramul

A Convolutional Neural Network (CNN) project for classifying plant leaf diseases using the [PlantVillage dataset](https://www.kaggle.com/datasets/emmarex/plantdisease), updated for modern Python 3.10+ and TensorFlow 2.16+ / Keras 3.

## Project Structure

- `PlantDiseaseDetection.py` — Training and evaluation script (CLI-configurable)
- `predict.py` — Single-image inference script
- `requirements.txt` — Python dependencies
- `Kaggle code with dataset` — Reference link to the original Kaggle notebook

## Setup

1. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   # Windows PowerShell
   .venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Download the PlantVillage dataset from Kaggle and extract it to `data/plantvillage/` (or pass its path with `--data-dir`). Both 1-level (`data/plantvillage/<class>/*.jpg`) and 2-level (`data/plantvillage/<group>/<class>/*.jpg`) directory layouts are supported automatically.

## Training

```bash
python PlantDiseaseDetection.py --data-dir data/plantvillage --epochs 25 --batch-size 32
```

Useful options:

| Flag | Default | Description |
| --- | --- | --- |
| `--data-dir` | auto-detected | Path to dataset root (`data/plantvillage`, `plantvillage`, or `../input/plantvillage`) |
| `--output-dir` | `outputs` | Directory for saved model, class names, and plots |
| `--epochs` | `25` | Maximum training epochs |
| `--batch-size` | `32` | Batch size |
| `--learning-rate` | `0.001` | Initial Adam learning rate |
| `--img-size` | `128` | Input image width/height in pixels (use `256` on GPU if desired) |
| `--max-per-class` | `200` | Max images per class (`0` loads all images) |
| `--test-size` | `0.2` | Validation split fraction |
| `--show-plots` | `false` | Show plots interactively after saving |

Outputs written to `outputs/`:

- `plant_disease_model.keras` — Final trained model
- `best_model.keras` — Best checkpoint by validation accuracy
- `class_names.json` — Ordered list of class labels
- `training_metrics.png` — Training/validation accuracy and loss curves

## Prediction

```bash
python predict.py path/to/leaf.jpg --model outputs/plant_disease_model.keras --labels outputs/class_names.json
```

## Key Fixes Applied

- Migrated deprecated Keras 2.x imports (`keras.layers.normalization`, `keras.layers.convolutional`, `keras.layers.core`, `ImageDataGenerator`, `fit_generator`) to modern `tensorflow.keras` / Keras 3 APIs.
- Fixed pixel normalization (`/ 225.0` → `/ 255.0`) and switched from `float16` to `float32`.
- Fixed loss function mismatch (`binary_crossentropy` → `categorical_crossentropy` for multi-class `softmax`).
- Fixed `Adam(lr=..., decay=...)` to `Adam(learning_rate=...)`.
- Fixed history metric keys (`acc`/`val_acc` → `accuracy`/`val_accuracy`) and plot label typos.
- Fixed list mutation while iterating over `.DS_Store` entries and added safe skipping of unreadable images.
- Converted BGR images from OpenCV to RGB during loading and inference.
- Replaced broken `pickle.dump(model, ...)` with native `.keras` model saving and JSON label export.
- Added stratified train/validation splitting, `ModelCheckpoint`, `ReduceLROnPlateau`, and `EarlyStopping`.
- Added CLI arguments, `predict.py`, `requirements.txt`, and `.gitignore`.

## Attribution

Originally based on [sumanismcse/Plant-Disease-Identification-using-CNN](https://github.com/sumanismcse/Plant-Disease-Identification-using-CNN). The original 2019 academic report `.docx` and Kaggle reference link are kept intact as upstream historical references.
