import csv
import json
import os
import platform
import time
import uuid
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import skimage
import cv2
from sklearn.model_selection import GridSearchCV, StratifiedKFold, StratifiedGroupKFold
from sklearn.metrics import f1_score, make_scorer

from src.data.dataset import EMOTIONS, extract_subject_ids, load_dataset
from src.evaluation.metrics import evaluate_and_save, save_confusion_matrices
from src.features.descriptors import extract_features
from src.models.train import build_model_searches, RANDOM_SEED


ROOT = Path(__file__).resolve().parent
RUN_ID = f"validated_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
RUN_DIR = ROOT / "outputs" / "validated" / RUN_ID
METRICS_DIR = RUN_DIR / "metrics"
FIGURES_DIR = RUN_DIR / "figures"
MODELS_DIR = RUN_DIR / "models"


def verify_groups(subjects: list[str | None], cv, X: np.ndarray, y: list[str]) -> dict:
    if subjects is None or all(subject is None for subject in subjects):
        folds = list(cv.split(X, y))
        return {"strategy": "stratified_image_level", "subject_overlap_checked": False,
                "fold_count": len(folds), "fold_support": [
                    {"train": sorted(set(np.asarray(y)[train].tolist())),
                     "validation": sorted(set(np.asarray(y)[validation].tolist()))}
                    for train, validation in folds
                ]}
    folds = list(cv.split(X, y, np.asarray(subjects)))
    records = []
    for train, validation in folds:
        train_subjects = set(np.asarray(subjects)[train])
        validation_subjects = set(np.asarray(subjects)[validation])
        records.append({
            "train_subjects": sorted(train_subjects),
            "validation_subjects": sorted(validation_subjects),
            "overlap": sorted(train_subjects & validation_subjects),
            "train_support": sorted(set(np.asarray(y)[train].tolist())),
            "validation_support": sorted(set(np.asarray(y)[validation].tolist())),
        })
    overlaps = [item["overlap"] for item in records]
    if any(overlaps):
        raise RuntimeError(f"JAFFE subject overlap detected: {overlaps}")
    if any(set(item["validation_support"]) != set(EMOTIONS) for item in records):
        raise RuntimeError("A JAFFE validation fold does not contain all six required classes.")
    return {"strategy": "stratified_group_kfold", "subject_overlap_checked": True,
            "fold_count": len(records), "folds": records}


def main() -> None:
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    all_results = []
    fold_reports = {}
    experiment_records = []

    selected_dataset = os.getenv("FER_DATASET")
    dataset_names = (selected_dataset,) if selected_dataset in {"CK", "JAFFE"} else ("CK", "JAFFE")
    for dataset_name in dataset_names:
        root = ROOT / "datasets" / dataset_name
        images, labels, paths, splits = load_dataset(root)
        train_mask = np.asarray([split == "train" for split in splits])
        test_mask = ~train_mask
        train_images = [image for image, keep in zip(images, train_mask) if keep]
        test_images = [image for image, keep in zip(images, test_mask) if keep]
        y_train = [label for label, keep in zip(labels, train_mask) if keep]
        y_test = [label for label, keep in zip(labels, test_mask) if keep]
        train_paths = [path for path, keep in zip(paths, train_mask) if keep]
        subjects = extract_subject_ids(train_paths, dataset_name)

        if dataset_name == "JAFFE":
            cv = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        else:
            cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)
        fold_reports[dataset_name] = verify_groups(subjects, cv, np.asarray(train_images), y_train)

        dataset_best = None
        for feature_name in ("lbp", "spatial_lbp", "hog", "fusion"):
            X_train = extract_features(train_images, feature_name)
            X_test = extract_features(test_images, feature_name)
            for estimator_name, (estimator, search_space) in build_model_searches().items():
                start = time.perf_counter()
                search = GridSearchCV(
                    estimator,
                    search_space,
                    cv=cv if dataset_name == "CK" else cv,
                    scoring=make_scorer(f1_score, average="macro", zero_division=0),
                    refit=True,
                    n_jobs=-1,
                )
                if dataset_name == "JAFFE":
                    search.fit(X_train, y_train, groups=np.asarray(subjects))
                else:
                    search.fit(X_train, y_train)
                fitted = search.best_estimator_
                y_pred = fitted.predict(X_test)
                elapsed = time.perf_elapsed if hasattr(time, "perf_elapsed") else time.perf_counter() - start

                prefix = f"{dataset_name}_{feature_name}_{estimator_name.replace(' ', '_')}"
                report = evaluate_and_save(y_test, y_pred, list(EMOTIONS), FIGURES_DIR, prefix)
                save_confusion_matrices(y_test, y_pred, list(EMOTIONS), FIGURES_DIR, prefix)
                macro = report["macro avg"]
                weighted = report["weighted avg"]
                per_class = {
                    label: {metric: report[label][metric] for metric in ("precision", "recall", "f1-score", "support")}
                    for label in EMOTIONS
                }
                row = {
                    "experiment_id": RUN_ID,
                    "dataset": dataset_name,
                    "features": feature_name,
                    "estimator": estimator_name,
                    "cv_primary_macro_f1": float(search.best_score_),
                    "cv_std_macro_f1": float(search.cv_results_["std_test_score"][search.best_index_]),
                    "test_accuracy": float(report["accuracy"]["score"]),
                    "test_balanced_accuracy": float(report["balanced_accuracy"]["score"]),
                    "test_macro_precision": float(macro["precision"]),
                    "test_macro_recall": float(macro["recall"]),
                    "test_macro_f1": float(macro["f1-score"]),
                    "test_weighted_f1": float(weighted["f1-score"]),
                    "parameters": search.best_params_,
                    "training_seconds": elapsed,
                    "per_class": per_class,
                }
                all_results.append(row)
                experiment_records.append({
                    "dataset": dataset_name,
                    "feature": feature_name,
                    "estimator": estimator_name,
                    "parameters": search.best_params_,
                    "cv": fold_reports[dataset_name],
                    "random_seed": RANDOM_SEED,
                    "primary_metric": "macro_f1",
                })

                if dataset_best is None or (
                    row["cv_primary_macro_f1"]
                ) > dataset_best["cv_primary_macro_f1"]:
                    dataset_best = dict(row)
                    dataset_best["_model"] = fitted

        if dataset_best is not None:
            model_path = MODELS_DIR / f"{dataset_name.lower()}_final_model.joblib"
            joblib.dump({
                "model": dataset_best["_model"],
                "dataset": dataset_name,
                "feature_type": dataset_best["features"],
                "labels": list(EMOTIONS),
                "resize": (128, 128),
                "experiment_id": RUN_ID,
                "selection_metric": "training_only_macro_f1",
                "cv_primary_macro_f1": dataset_best["cv_primary_macro_f1"],
                "parameters": dataset_best["parameters"],
                "software": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "opencv": cv2.__version__,
                    "sklearn": sklearn.__version__,
                    "scikit_image": skimage.__version__,
                    "joblib": joblib.__version__,
                },
            }, model_path)
            dataset_best["model_path"] = str(model_path)
            dataset_best.pop("_model", None)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(all_results).to_csv(METRICS_DIR / "validated_model_comparison.csv", index=False)
    (METRICS_DIR / "validated_model_comparison.json").write_text(json.dumps(all_results, indent=2), encoding="utf-8")
    (METRICS_DIR / "cross_validation_verification.json").write_text(json.dumps(fold_reports, indent=2), encoding="utf-8")
    (METRICS_DIR / "experiment_config.json").write_text(json.dumps({
        "experiment_id": RUN_ID,
        "random_seed": RANDOM_SEED,
        "primary_metric": "macro_f1",
        "test_selection_policy": "Final test set used only after training-only CV model selection",
        "nested_cv": "Not used: only 7 JAFFE training subjects are available, making stable nested grouped folds infeasible",
        "feature_configs": ["lbp", "spatial_lbp", "hog", "fusion"],
        "software": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "opencv": cv2.__version__,
            "sklearn": sklearn.__version__,
            "scikit_image": skimage.__version__,
            "joblib": joblib.__version__,
        },
        "experiments": experiment_records,
    }, indent=2), encoding="utf-8")

    print(json.dumps({"experiment_id": RUN_ID, "results": all_results, "fold_reports": fold_reports}, indent=2))


if __name__ == "__main__":
    main()
