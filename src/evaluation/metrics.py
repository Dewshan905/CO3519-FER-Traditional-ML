from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
)


def evaluate_and_save(y_true, y_pred, labels, output_dir: Path, prefix: str) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    report = classification_report(y_true, y_pred, labels=labels, output_dict=True, zero_division=0)
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=labels, xticks_rotation=45, ax=ax, cmap="Blues", colorbar=False
    )
    ax.set_title(f"{prefix} Confusion Matrix")
    fig.tight_layout()
    fig.savefig(output_dir / f"{prefix.lower().replace(' ', '_')}_confusion_matrix.png", dpi=180)
    plt.close(fig)
    report["accuracy"] = {"score": accuracy_score(y_true, y_pred)}
    report["balanced_accuracy"] = {"score": balanced_accuracy_score(y_true, y_pred)}
    return report


def save_confusion_matrices(y_true, y_pred, labels, output_dir: Path, prefix: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for normalized in (False, True):
        fig, ax = plt.subplots(figsize=(8, 7))
        ConfusionMatrixDisplay.from_predictions(
            y_true,
            y_pred,
            labels=labels,
            normalize="true" if normalized else None,
            values_format=".2f" if normalized else "d",
            xticks_rotation=45,
            ax=ax,
            cmap="Blues",
            colorbar=False,
        )
        suffix = "normalized" if normalized else "raw"
        ax.set_title(f"{prefix} {suffix.capitalize()} Confusion Matrix")
        fig.tight_layout()
        fig.savefig(output_dir / f"{prefix.lower().replace(' ', '_')}_{suffix}_confusion_matrix.png", dpi=180)
        plt.close(fig)
