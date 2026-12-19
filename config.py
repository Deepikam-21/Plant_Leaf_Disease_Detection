from pathlib import Path
ROOT = Path(__file__).resolve().parent
DATA = ROOT / "dataset"
RAW, TRAIN, VAL, TEST = (DATA / n for n in ("raw", "train", "validation", "test"))
MODELS, RESULTS = ROOT / "models", ROOT / "results"
GALLERY = ROOT / "assets" / "gallery"
MODEL_PATH = MODELS / "Plant_Leaf_Disease_CNN.keras"
CLASSES_PATH = MODELS / "class_names.json"
IMG_SIZE, BATCH, SEED = 224, 32, 42
EXTS = {".jpg", ".jpeg", ".png"}
