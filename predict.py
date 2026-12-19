
"""Model loading and prediction helpers."""
import json
import numpy as np

from config import MODELS, MODEL_PATH, CLASSES_PATH
from utils.preprocessing import load_image

MOBILENET_PATH = MODELS / "Plant_Leaf_Disease_MobileNetV2.keras"
MOBILENET_CLASSES_PATH = MODELS / "class_names_mobilenet.json"


def load_model_and_classes(model_choice="MobileNetV2"):
    import tensorflow as tf

    if model_choice == "Original CNN":
        model_path = MODEL_PATH
        classes_path = CLASSES_PATH
    else:
        model_path = MOBILENET_PATH
        classes_path = MOBILENET_CLASSES_PATH

    if not model_path.exists() or not classes_path.exists():
        raise FileNotFoundError(
            f"Model files missing: {model_path} or {classes_path}"
        )

    model = tf.keras.models.load_model(model_path)
    names = json.loads(classes_path.read_text(encoding="utf-8"))

    if model.output_shape[-1] != len(names):
        raise ValueError("Model and class names do not match.")

    return model, names


def predict(source, model, names, top=3):
    # MobileNetV2 preprocessing is already inside the model.
    image = load_image(source)
    probs = model.predict(image[np.newaxis], verbose=0)[0]

    indices = np.argsort(probs)[::-1][:top]

    return [(names[i], float(probs[i])) for i in indices]


def split_label(label):
    plant, _, disease = label.partition("___")
    return plant.replace("_", " "), disease.replace("_", " ").strip()
