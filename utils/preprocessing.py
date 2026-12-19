"""One image pipeline shared by training, evaluation and prediction."""
import cv2
import numpy as np
from PIL import Image, ImageOps
from config import IMG_SIZE

def load_image(source):
    """Path or file object -> float32 RGB (224,224,3), 0-255. The model rescales internally."""
    with Image.open(source) as im:
        if im.format not in ("JPEG", "PNG"):
            raise ValueError("Only JPG and PNG images are supported.")
        rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    return cv2.resize(rgb, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_AREA).astype("float32")


def assess_leaf_image(source):
    """Conservative visual checks; these are heuristics, not a plant classifier."""
    image = load_image(source).astype("uint8")
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    sharpness = cv2.Laplacian(gray, cv2.CV_64F).var()
    if sharpness < 10:
        return "unclear"

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    plant_colors = cv2.inRange(
        hsv,
        np.array([15, 35, 25], dtype=np.uint8),
        np.array([100, 255, 255], dtype=np.uint8),
    )
    plant_colors = cv2.morphologyEx(
        plant_colors,
        cv2.MORPH_OPEN,
        np.ones((3, 3), dtype=np.uint8),
    )
    color_ratio = cv2.countNonZero(plant_colors) / plant_colors.size
    component_count, _, component_stats, _ = cv2.connectedComponentsWithStats(
        plant_colors,
        connectivity=8,
    )
    largest_region = (
        component_stats[1:component_count, cv2.CC_STAT_AREA].max()
        if component_count > 1
        else 0
    )
    if color_ratio < 0.08 or largest_region / plant_colors.size < 0.02:
        return "not_leaf"
    return None
