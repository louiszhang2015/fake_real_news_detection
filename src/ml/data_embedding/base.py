"""Shared interface for fitted text representations."""

from abc import ABC, abstractmethod

from scipy.sparse import csr_matrix


class DataEmbedding(ABC):
    """Define how an encoder learns training features and encodes unseen text."""

    @abstractmethod
    def fit_transform(self, training_texts: list[str]) -> csr_matrix:
        """Learn from training text only and return its feature matrix."""
        raise NotImplementedError

    @abstractmethod
    def transform(self, texts: list[str]) -> csr_matrix:
        """Encode validation or test text without changing the learned state."""
        raise NotImplementedError
