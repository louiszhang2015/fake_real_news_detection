"""Linear support-vector classification for sparse text features."""

from typing import Literal, cast, override

from scipy.sparse import csr_matrix
from sklearn.svm import LinearSVC

from src.ml.classifiers.base import Classifier


class LinearSVMClassifier(Classifier):
    """Learn a regularized separating boundary using squared hinge loss."""

    def __init__(
        self,
        c: float = 1.0,
        max_iter: int = 10_000,
        class_weight: Literal["balanced"] | None = None,
    ) -> None:
        """Set inverse regularization, iteration limit and optional class balancing."""
        self._model: LinearSVC = LinearSVC(
            C=c,
            max_iter=max_iter,
            class_weight=class_weight,
            dual=True,
            random_state=42,
        )

    @override
    def fit(self, features: csr_matrix, labels: list[str]) -> None:
        """Learn the separating boundary from training data only."""
        _ = self._model.fit(features, labels)

    @override
    def predict(self, features: csr_matrix) -> list[str]:
        """Predict labels in input order; fitting must have completed first."""
        return cast(list[str], self._model.predict(features).tolist())
