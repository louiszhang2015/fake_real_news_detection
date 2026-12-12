"""Shared interface for classifiers operating on sparse text features."""

from abc import ABC, abstractmethod

from scipy.sparse import csr_matrix


class Classifier(ABC):
    """Fit a classifier on training features and predict labels for unseen data."""

    @abstractmethod
    def fit(self, features: csr_matrix, labels: list[str]) -> None:
        """Learn model parameters from training features and matching labels."""
        raise NotImplementedError

    @abstractmethod
    def predict(self, features: csr_matrix) -> list[str]:
        """Return one predicted label per row without changing model parameters."""
        raise NotImplementedError
