import argparse, json, random
import numpy as np
import tensorflow as tf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorflow.keras import layers, callbacks
from config import *
from utils.preprocessing import load_image

def list_files(folder, names, limit=None):
    files, y = [], []
    for i, name in enumerate(names):
        found = sorted(p for p in (folder / name).glob("*") if p.suffix.lower() in EXTS)
        random.Random(SEED).shuffle(found)
        for p in found[:limit]:
            files.append(str(p))
            y.append(i)
    return files, y

def make_ds(files, y, shuffle=False):
    ds = tf.data.Dataset.from_tensor_slices((files, y))
    if shuffle:
        ds = ds.shuffle(len(files), seed=SEED)
    def load(path, label):
        img = tf.numpy_function(lambda p: load_image(p.decode()), [path], tf.float32)
        img.set_shape((IMG_SIZE, IMG_SIZE, 3))
        return img, label
    return ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(BATCH).prefetch(tf.data.AUTOTUNE)

def build_model(n):
    x = inp = layers.Input((IMG_SIZE, IMG_SIZE, 3))
    x = layers.RandomFlip("horizontal_and_vertical")(x)
    x = layers.RandomRotation(0.1)(x)
    x = layers.RandomZoom(0.1)(x)
    x = layers.Rescaling(1 / 255)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = layers.BatchNormalization()(x)
        x = layers.ReLU()(x)
        x = layers.MaxPooling2D()(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    model = tf.keras.Model(inp, layers.Dense(n, activation="softmax")(x))
    model.compile("adam", "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--max-per-class", type=int, help="limit training images for a quicker run")
    args = ap.parse_args()
    tf.keras.utils.set_random_seed(SEED)
    names = sorted(p.name for p in TRAIN.iterdir() if p.is_dir())
    if len(names) < 2:
        raise SystemExit("Run prepare_dataset.py first.")
    files, y = list_files(TRAIN, names, args.max_per_class)
    vfiles, vy = list_files(VAL, names)
    MODELS.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    CLASSES_PATH.write_text(json.dumps(names, indent=2))
    model = build_model(len(names))
    hist = model.fit(make_ds(files, y, True), validation_data=make_ds(vfiles, vy), epochs=args.epochs,
        callbacks=[
            callbacks.EarlyStopping(patience=5, restore_best_weights=True),
            callbacks.ModelCheckpoint(str(MODEL_PATH), save_best_only=True),
            callbacks.ReduceLROnPlateau(patience=2, factor=0.3),
        ]).history
    data = {k: [float(v) for v in vals] for k, vals in hist.items()}
    data["train_images"], data["classes"] = len(files), len(names)
    (RESULTS / "history.json").write_text(json.dumps(data, indent=2))
    for key, fname in (("accuracy", "accuracy_graph.png"), ("loss", "loss_graph.png")):
        plt.figure()
        plt.plot(data[key], label="Training")
        plt.plot(data["val_" + key], label="Validation")
        plt.xlabel("Epoch")
        plt.ylabel(key.title())
        plt.legend()
        plt.savefig(RESULTS / fname, dpi=150)
        plt.close()
    print("Saved", MODEL_PATH, "- now run: python evaluate_model.py")

if __name__ == "__main__":
    main()
