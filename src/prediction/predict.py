import cv2
import joblib
from pathlib import Path

from src.features.descriptors import extract_features
from src.preprocessing.face_detection import preprocess_external_image


def predict_image(model_path: str | Path, image_path: str | Path) -> str:
    model_path = Path(model_path)
    image_path = Path(image_path)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    bundle = joblib.load(model_path)
    size = tuple(bundle.get("resize", (128, 128)))
    image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    vector = extract_features([image], bundle.get("feature_type", "hog"))
    label = bundle["model"].predict(vector)[0]
    return str(label)


def predict_external_image(model_path: str | Path, image_path: str | Path) -> str:
    bundle = joblib.load(model_path)
    size = tuple(bundle.get("resize", (128, 128)))
    image = preprocess_external_image(image_path, size)
    vector = extract_features([image], bundle.get("feature_type", "hog"))
    label = bundle["model"].predict(vector)[0]
    return str(label)
