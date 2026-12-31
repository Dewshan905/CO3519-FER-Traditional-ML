import cv2
import numpy as np
from skimage.feature import hog, local_binary_pattern
from collections.abc import Iterable


def extract_lbp(image: np.ndarray, radius: int = 1, points: int = 8) -> np.ndarray:
    pattern = local_binary_pattern(image, P=points, R=radius, method="uniform")
    histogram, _ = np.histogram(pattern, bins=np.arange(0, points + 3), range=(0, points + 2))
    histogram = histogram.astype(np.float32)
    return histogram / (histogram.sum() + 1e-12)


def extract_hog(image: np.ndarray) -> np.ndarray:
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(16, 16),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
        feature_vector=True,
    ).astype(np.float32)


def extract_spatial_lbp(
    image: np.ndarray,
    radius: int = 1,
    points: int = 8,
    grid: tuple[int, int] = (4, 4),
) -> np.ndarray:
    pattern = local_binary_pattern(image, P=points, R=radius, method="uniform")
    rows, cols = grid
    height, width = pattern.shape
    histogram_parts = []
    for row in range(rows):
        y0 = row * height // rows
        y1 = (row + 1) * height // rows
        for col in range(cols):
            x0 = col * width // cols
            x1 = (col + 1) * width // cols
            block = pattern[y0:y1, x0:x1]
            histogram, _ = np.histogram(
                block,
                bins=np.arange(0, points + 3),
                range=(0, points + 2),
            )
            histogram = histogram.astype(np.float32)
            histogram_parts.append(histogram / (histogram.sum() + 1e-12))
    return np.concatenate(histogram_parts)


def normalise_fusion_block(feature: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(feature))
    if norm <= 0:
        return feature.astype(np.float32)
    return (feature / norm).astype(np.float32)


def extract_features(images: Iterable[np.ndarray], feature_type: str) -> np.ndarray:
    vectors = []
    for image in images:
        image = cv2.equalizeHist(image)
        if feature_type == "lbp":
            vectors.append(extract_lbp(image))
        elif feature_type == "hog":
            vectors.append(extract_hog(image))
        elif feature_type == "fusion":
            lbp = normalise_fusion_block(extract_lbp(image))
            hog_feature = normalise_fusion_block(extract_hog(image))
            vectors.append(np.concatenate([lbp, hog_feature]))
        elif feature_type == "spatial_lbp":
            vectors.append(extract_spatial_lbp(image))
        else:
            raise ValueError(f"Unsupported feature type: {feature_type}")
    return np.vstack(vectors)
