from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class FaceCropResult:
    crop: np.ndarray
    box: tuple[int, int, int, int]


class FaceDetectionError(ValueError):
    pass


def load_haar_cascade():
    cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
    cascade = cv2.CascadeClassifier(str(cascade_path))
    if cascade.empty():
        raise FaceDetectionError("OpenCV Haar Cascade was unavailable.")
    return cascade


def detect_largest_face(image: np.ndarray) -> FaceCropResult:
    if image is None or image.size == 0:
        raise FaceDetectionError("Invalid image.")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    gray = cv2.equalizeHist(gray)
    cascade = load_haar_cascade()
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
    if len(faces) == 0:
        raise FaceDetectionError("No face detected.")
    x, y, w, h = max(faces, key=lambda box: int(box[2] * box[3]))
    crop = gray[y:y + h, x:x + w]
    if crop.size == 0:
        raise FaceDetectionError("Detected face crop was empty.")
    return FaceCropResult(crop=crop, box=(int(x), int(y), int(w), int(h)))


def preprocess_external_image(image_path: str | Path, size: tuple[int, int] = (128, 128)) -> np.ndarray:
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {path}")
    crop = detect_largest_face(image).crop
    crop = cv2.resize(crop, size, interpolation=cv2.INTER_AREA)
    return cv2.equalizeHist(crop)
