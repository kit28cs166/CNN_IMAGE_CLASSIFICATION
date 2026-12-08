"""Train and evaluate a CNN for cats-vs-dogs image classification."""

import argparse
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


DATASET_URL = (
    "https://download.mlcc.google.com/mledu-datasets/"
    "cats_and_dogs_filtered.zip"
)
PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"
DATASET_DIR = DATA_DIR / "cats_and_dogs_filtered"
ARCHIVE_PATH = DATA_DIR / "cats_and_dogs_filtered.zip"
MODEL_PATH = PROJECT_DIR / "artifacts" / "dog_cat_cnn.keras"
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42


def extract_archive_safely(archive_path: Path, destination: Path) -> None:
    """Extract the dataset only when every archive entry stays in destination."""
    root = destination.resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if os.path.commonpath((str(root), str(target))) != str(root):
                raise ValueError(f"Unsafe path in dataset archive: {member.filename}")
        archive.extractall(destination)


def ensure_dataset() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if (DATASET_DIR / "train").is_dir() and (
        DATASET_DIR / "validation"
    ).is_dir():
        return

    if not ARCHIVE_PATH.is_file():
        temporary_path = ARCHIVE_PATH.with_suffix(".zip.tmp")
        try:
            with urllib.request.urlopen(DATASET_URL, timeout=60) as response:
                with temporary_path.open("wb") as downloaded:
                    shutil.copyfileobj(response, downloaded)
            temporary_path.replace(ARCHIVE_PATH)
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    extract_archive_safely(ARCHIVE_PATH, DATA_DIR)
    if not (DATASET_DIR / "train").is_dir() or not (
        DATASET_DIR / "validation"
    ).is_dir():
        raise FileNotFoundError(
            "The downloaded archive does not contain the expected train/validation "
            "directories."
        )


def make_datasets():
    train_directory = DATASET_DIR / "train"
    test_directory = DATASET_DIR / "validation"
    common = {
        "labels": "binary",
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
    }

    training = tf.keras.utils.image_dataset_from_directory(
        train_directory,
        validation_split=0.2,
        subset="training",
        **common,
    )
    validation = tf.keras.utils.image_dataset_from_directory(
        train_directory,
        validation_split=0.2,
        subset="validation",
        **common,
    )
    testing = tf.keras.utils.image_dataset_from_directory(
        test_directory,
        labels="binary",
        image_size=IMAGE_SIZE,
        batch_size=BATCH_SIZE,
        shuffle=False,
    )

    autotune = tf.data.AUTOTUNE
    training = training.prefetch(autotune)
    validation = validation.prefetch(autotune)
    testing = testing.prefetch(autotune)
    return training, validation, testing


def build_model() -> tf.keras.Model:
    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(*IMAGE_SIZE, 3)),
            tf.keras.layers.Rescaling(1.0 / 255),
            tf.keras.layers.RandomFlip("horizontal"),
            tf.keras.layers.Conv2D(32, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(64, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.Conv2D(128, 3, activation="relu", padding="same"),
            tf.keras.layers.MaxPooling2D(),
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(128, activation="relu"),
            tf.keras.layers.Dropout(0.35),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    return model


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a cats-vs-dogs CNN."
    )
    parser.add_argument("--epochs", type=int, default=12)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    tf.keras.utils.set_random_seed(SEED)
    ensure_dataset()
    training, validation, testing = make_datasets()

    model = build_model()
    model.fit(
        training,
        validation_data=validation,
        epochs=args.epochs,
        callbacks=[
            tf.keras.callbacks.EarlyStopping(
                monitor="val_loss",
                patience=3,
                restore_best_weights=True,
            )
        ],
    )

    probabilities = model.predict(testing).ravel()
    actual = np.concatenate([labels.numpy().ravel() for _, labels in testing]).astype(
        int
    )
    predicted = (probabilities >= 0.5).astype(int)
    scores = {
        "accuracy": accuracy_score(actual, predicted),
        "precision": precision_score(actual, predicted, zero_division=0),
        "recall": recall_score(actual, predicted, zero_division=0),
        "f1_score": f1_score(actual, predicted, zero_division=0),
        "roc_auc": roc_auc_score(actual, probabilities),
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    print("Held-out evaluation metrics:")
    for name, value in scores.items():
        print(f"{name}: {value:.4f}")
    print(f"Saved model: {MODEL_PATH}")


if __name__ == "__main__":
    main()
