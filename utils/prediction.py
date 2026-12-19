
import json
import numpy as np
import tensorflow as tf

from config import MODEL_PATH, CLASSES_PATH, MODELS
from utils.preprocessing import load_image

MOBILENET_PATH = MODELS / "Plant_Leaf_Disease_MobileNetV2.keras"
MOBILENET_CLASSES_PATH = MODELS / "class_names_mobilenet.json"


def load_model_and_classes(model_choice="MobileNetV2"):

    # Select the correct model and class names
    if model_choice == "MobileNetV2":
        model_path = MOBILENET_PATH
        classes_path = MOBILENET_CLASSES_PATH

    elif model_choice == "Original CNN":
        model_path = MODEL_PATH
        classes_path = CLASSES_PATH

    else:
        raise ValueError(
            f"Unsupported model selection: {model_choice}"
        )

    # Verify model exists
    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
        )

    # Verify class names exist
    if not classes_path.exists():
        raise FileNotFoundError(
            f"Class names not found: {classes_path}"
        )

    # Load trained model
    model = tf.keras.models.load_model(model_path)

    # Load class names
    names = json.loads(
        classes_path.read_text(encoding="utf-8")
    )

    # Validate output classes
    if model.output_shape[-1] != len(names):
        raise ValueError(
            "Model output classes and class names do not match."
        )

    return model, names


def predict(source, model, names, top=3):

    # Load and preprocess uploaded image
    image = load_image(source)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    # Generate predictions
    probabilities = model.predict(
        image,
        verbose=0
    )[0]

    # Select top predictions
    indices = np.argsort(probabilities)[::-1][:top]

    return [
        (names[i], float(probabilities[i]))
        for i in indices
    ]


def split_label(label):

    plant, _, disease = label.partition("___")

    return (
        plant.replace("_", " "),
        disease.replace("_", " ").strip()
    )
