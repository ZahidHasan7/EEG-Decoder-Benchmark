"""Confusion matrix visualization."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay


def save_confusion_matrix(matrix, class_names, output: str | Path, normalize=None) -> None:
    matrix = np.asarray(matrix)
    if matrix.shape != (len(class_names), len(class_names)):
        raise ValueError("Confusion matrix dimensions do not match class names")
    display = ConfusionMatrixDisplay(matrix, display_labels=class_names)
    display.plot(cmap="Blues", values_format=".2f" if normalize else "d")
    display.figure_.tight_layout()
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    display.figure_.savefig(output, dpi=200)
    plt.close(display.figure_)
