from pathlib import Path

import cv2
import numpy as np
import pytest

from src.data.dataset import load_dataset
from src.features.descriptors import extract_lbp, extract_hog
from src.prediction.predict import predict_image
from src.data.dataset import DatasetValidationError, validate_dataset
from src.features.descriptors import extract_spatial_lbp, extract_features
from src.models.train import build_model_searches
from src.preprocessing.face_detection import detect_largest_face, FaceDetectionError


ROOT = Path(__file__).resolve().parents[1]


def test_dataset_loader_has_all_required_labels():
    images, labels, paths, splits = load_dataset(ROOT / "datasets" / "CK")
    assert len(images) == len(labels) == len(paths) == len(splits)
    assert set(labels) == {"Neutral", "Angry", "Happy", "Surprise", "Sad", "Fear"}


def test_preprocessing_resizes_to_128():
    images, _, _, _ = load_dataset(ROOT / "datasets" / "JAFFE")
    assert all(image.shape == (128, 128) for image in images)


def test_lbp_feature_is_normalised():
    image = np.zeros((128, 128), dtype=np.uint8)
    feature = extract_lbp(image)
    assert feature.shape[0] == 10
    assert np.isclose(feature.sum(), 1.0)


def test_hog_feature_is_not_empty():
    feature = extract_hog(np.zeros((128, 128), dtype=np.uint8))
    assert feature.shape[0] > 0
    assert np.isfinite(feature).all()


def test_invalid_prediction_image_is_reported(tmp_path):
    model = ROOT / "models" / "ck_hog_gaussian_nb.joblib"
    missing = tmp_path / "missing.jpg"
    with pytest.raises(FileNotFoundError):
        predict_image(model, missing)


def test_invalid_dataset_name_is_rejected(tmp_path):
    with pytest.raises(DatasetValidationError):
        validate_dataset(tmp_path)


def test_explicit_ck_has_all_six_labels():
    summary = validate_dataset(ROOT / "datasets" / "CK")
    assert set(summary["splits"]["train"]["class_counts"]) == {"Neutral", "Angry", "Happy", "Surprise", "Sad", "Fear"}
    assert set(summary["splits"]["test"]["class_counts"]) == {"Neutral", "Angry", "Happy", "Surprise", "Sad", "Fear"}


def test_spatial_lbp_dimension_and_finite_values():
    feature = extract_spatial_lbp(np.zeros((128, 128), dtype=np.uint8))
    assert feature.shape == (160,)
    assert np.isfinite(feature).all()


def test_fusion_dimensions_are_consistent():
    image = np.zeros((128, 128), dtype=np.uint8)
    fusion = extract_features([image], "fusion")
    hog = extract_features([image], "hog")
    lbp = extract_features([image], "lbp")
    assert fusion.shape[1] == hog.shape[1] + lbp.shape[1]


def test_all_four_model_searches_are_available():
    searches = build_model_searches()
    assert {"SVM", "KNN", "Decision Tree", "Gaussian NB-original", "Gaussian NB-scaled"} == set(searches)


def test_no_face_in_synthetic_image_is_reported():
    with pytest.raises(FaceDetectionError):
        detect_largest_face(np.zeros((128, 128, 3), dtype=np.uint8))
