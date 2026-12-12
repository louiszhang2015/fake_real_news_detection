"""Count classification outcomes and plot them with explicit axis labels."""

# Matplotlib's plotting methods expose untyped **kwargs in their type stubs.
# pyright: reportUnknownMemberType=false

from pathlib import Path

from matplotlib.axes import Axes
from matplotlib.figure import Figure

from src.data_process.models import Label


class ConfusionMatrixPlotter:
    """Visualize predictions with actual labels as rows and predictions as columns.

    Label order is always [fake, real]. The upper-right cell counts fake articles
    missed by the model; the lower-left counts real articles incorrectly flagged.
    This class only evaluates supplied predictions and never fits a model.
    """

    @classmethod
    def calculate(cls, actual: list[str], predicted: list[str]) -> list[list[int]]:
        """Count outcomes, rejecting empty inputs, unequal lengths or invalid labels."""
        if not actual:
            raise ValueError("Cannot plot a confusion matrix without actual labels")
        indexes: dict[Label, int] = {Label.FAKE: 0, Label.REAL: 1}
        matrix: list[list[int]] = [[0, 0], [0, 0]]
        actual_label: str
        predicted_label: str
        for actual_label, predicted_label in zip(actual, predicted, strict=True):
            row: int = indexes[Label(actual_label)]
            column: int = indexes[Label(predicted_label)]
            matrix[row][column] += 1
        return matrix

    @classmethod
    def plot(
        cls,
        actual: list[str],
        predicted: list[str],
        output_path: Path,
        title: str = "Validation confusion matrix",
    ) -> Path:
        """Save a count-based PNG plot and return its path.

        Args:
            actual: Ground-truth fake/real labels, in article order.
            predicted: Model predictions in the same order.
            output_path: PNG destination; parent directories are created.
            title: Plot title describing the selected model and dataset split.
        """
        matrix: list[list[int]] = cls.calculate(actual, predicted)
        figure: Figure = Figure(figsize=(7, 6), layout="constrained")
        axes: Axes = figure.subplots()
        _ = axes.imshow(matrix, cmap="Blues", vmin=0)
        _ = axes.set_xticks([0, 1], labels=["Fake", "Real"])
        _ = axes.set_yticks([0, 1], labels=["Fake", "Real"])
        _ = axes.set_xlabel("Predicted label")
        _ = axes.set_ylabel("Actual label")
        _ = axes.set_title(title, pad=16)
        cls.annotate(axes, matrix)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, format="png", dpi=180)
        return output_path

    @classmethod
    def annotate(cls, axes: Axes, matrix: list[list[int]]) -> None:
        """Write each count in a contrasting color for readable dark/light cells."""
        threshold: float = max(max(row) for row in matrix) / 2
        row: int
        values: list[int]
        for row, values in enumerate(matrix):
            column: int
            count: int
            for column, count in enumerate(values):
                _ = axes.text(
                    column,
                    row,
                    f"{count:,}",
                    ha="center",
                    va="center",
                    color="white" if count > threshold else "#15324f",
                    fontsize=18,
                )
