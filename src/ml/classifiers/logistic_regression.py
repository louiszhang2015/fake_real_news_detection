"""Logistic regression for sparse text features."""

from typing import Literal, cast, override

from scipy.sparse import csr_matrix
from sklearn.linear_model import LogisticRegression

from src.ml.classifiers.base import Classifier


class LogisticRegressionClassifier(Classifier):
    """Learn a regularized linear decision function using logistic loss."""

    def __init__(
        self,
        alpha: float = 1.0,
        max_iter: int = 1000,
        class_weight: Literal["balanced"] | None = None,
    ) -> None:
        """Set regularization strength, iteration limit and optional class balancing."""
        self._model: LogisticRegression = LogisticRegression(
            # alpha replaces C in sklearn 1.10; its stubs still expose the old API.
            alpha=alpha,  # pyright: ignore[reportCallIssue]
            max_iter=max_iter,
            class_weight=class_weight,
            random_state=42,
        )

    @override
    def fit(self, features: csr_matrix, labels: list[str]) -> None:
        """Learn feature coefficients from training data only."""
        _ = self._model.fit(features, labels)

    @override
    def predict(self, features: csr_matrix) -> list[str]:
        """Predict labels in input order; fitting must have completed first."""
        return cast(list[str], self._model.predict(features).tolist())
