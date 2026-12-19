"""Train a separate MobileNetV2 plant-disease classifier.

Uses the existing dataset folders and preprocessing pipeline.
The existing CNN model is NOT overwritten.
"""
import argparse
import json
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import layers, callbacks
from config import *
from utils.preprocessing import load_image

MOBILENET_PATH = MODELS / "Plant_Leaf_Disease_MobileNetV2.keras"
MOBILENET_CLASSES = MODELS / "class_names_mobilenet.json"

def list_files(folder, names, limit=None):
    files, labels = [], []
    for index, name in enumerate(names):
        found = sorted(
            p for p in (folder / name).glob("*")
            if p.suffix.lower() in EXTS
        )
        random.Random(SEED).shuffle(found)
        selected = found[:limit] if limit else found
        files.extend(str(p) for p in selected)
        labels.extend([index] * len(selected))
    return files, labels

def make_dataset(files, labels, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((files, labels))
    if shuffle:
        ds = ds.shuffle(len(files), seed=SEED, reshuffle_each_iteration=True)

    def load(path, label):
        image = tf.numpy_function(
            lambda p: load_image(p.decode("utf-8")),
            [path],
            tf.float32
        )
        image.set_shape((IMG_SIZE, IMG_SIZE, 3))
        return image, label

    return (
        ds.map(load, num_parallel_calls=tf.data.AUTOTUNE)
          .batch(BATCH)
          .prefetch(tf.data.AUTOTUNE)
    )

def build_model(number_of_classes):
    inputs = layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3), name="leaf_image")

    # Training augmentation only; disabled automatically during validation/inference.
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.08)(x)
    x = layers.RandomZoom(0.10)(x)

    # MobileNetV2 expects pixels transformed to [-1, 1].
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    backbone = tf.keras.applications.MobileNetV2(
        input_shape=(IMG_SIZE, IMG_SIZE, 3),
        include_top=False,
        weights="imagenet"
    )
    backbone.trainable = False

    x = backbone(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.30)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.25)(x)
    outputs = layers.Dense(number_of_classes, activation="softmax")(x)

    model = tf.keras.Model(inputs, outputs, name="PlantDisease_MobileNetV2")
    return model, backbone

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=8,
                        help="epochs for the frozen-backbone stage")
    parser.add_argument("--fine-tune-epochs", type=int, default=5,
                        help="epochs for fine-tuning")
    parser.add_argument("--max-per-class", type=int, default=300,
                        help="maximum training images per class; omit limit with 0")
    args = parser.parse_args()

    if args.epochs < 1 or args.fine_tune_epochs < 0:
        raise SystemExit("Epoch counts must be positive (fine-tune may be 0).")

    tf.keras.utils.set_random_seed(SEED)
    names = sorted(p.name for p in TRAIN.iterdir() if p.is_dir())
    if len(names) < 2:
        raise SystemExit("Training class folders not found. Run prepare_dataset.py first.")

    limit = args.max_per_class or None
    train_files, train_labels = list_files(TRAIN, names, limit)
    val_files, val_labels = list_files(VAL, names)
    if not train_files or not val_files:
        raise SystemExit("Training or validation images are missing.")

    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    # Remove a prior experiment checkpoint so it cannot be mistaken for this run.
    if MOBILENET_PATH.exists():
        MOBILENET_PATH.unlink()

    MOBILENET_CLASSES.write_text(json.dumps(names, indent=2))
    train_ds = make_dataset(train_files, train_labels, shuffle=True)
    val_ds = make_dataset(val_files, val_labels)

    model, backbone = build_model(len(names))
    checkpoint = callbacks.ModelCheckpoint(
        str(MOBILENET_PATH), monitor="val_accuracy",
        mode="max", save_best_only=True, verbose=1
    )
    early_stop = callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )
    reduce_lr = callbacks.ReduceLROnPlateau(
        monitor="val_loss", patience=2, factor=0.3, min_lr=1e-7
    )

    print(f"Classes: {len(names)} | Training images: {len(train_files)} "
          f"| Validation images: {len(val_files)}")
    print("Stage 1: training the new classification head.")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    history1 = model.fit(
        train_ds, validation_data=val_ds, epochs=args.epochs,
        callbacks=[checkpoint, early_stop, reduce_lr]
    )

    histories = [history1]
    if args.fine_tune_epochs > 0:
        print("Stage 2: fine-tuning the last MobileNetV2 layers.")
        backbone.trainable = True
        # Fine-tune only the last 30 layers; keep BatchNorm layers frozen.
        for layer in backbone.layers[:-30]:
            layer.trainable = False
        for layer in backbone.layers:
            if isinstance(layer, layers.BatchNormalization):
                layer.trainable = False

        model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=1e-5),
            loss="sparse_categorical_crossentropy",
            metrics=["accuracy"]
        )
        history2 = model.fit(
            train_ds, validation_data=val_ds,
            epochs=args.fine_tune_epochs,
            callbacks=[checkpoint, early_stop, reduce_lr]
        )
        histories.append(history2)

    combined = {}
    for key in ("accuracy", "val_accuracy", "loss", "val_loss"):
        combined[key] = []
        for hist in histories:
            combined[key].extend(float(v) for v in hist.history.get(key, []))
    combined["train_images"] = len(train_files)
    combined["validation_images"] = len(val_files)
    combined["classes"] = len(names)
    combined["architecture"] = "MobileNetV2"
    (RESULTS / "mobilenet_history.json").write_text(
        json.dumps(combined, indent=2)
    )

    for key, filename in (
        ("accuracy", "mobilenet_accuracy_graph.png"),
        ("loss", "mobilenet_loss_graph.png")
    ):
        plt.figure()
        plt.plot(combined[key], label="Training")
        plt.plot(combined["val_" + key], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(key.replace("_", " ").title())
        plt.legend()
        plt.tight_layout()
        plt.savefig(RESULTS / filename, dpi=150)
        plt.close()

    print(f"Saved best MobileNetV2 model: {MOBILENET_PATH}")
    print("Next run: python evaluate_mobilenet.py")

if __name__ == "__main__":
    main()
