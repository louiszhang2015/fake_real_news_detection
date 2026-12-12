"""Multinomial Naive Bayes for nonnegative word counts or TF-IDF features."""

from typing import cast, override

from scipy.sparse import csr_matrix
from sklearn.naive_bayes import MultinomialNB

from src.ml.classifiers.base import Classifier


class NaiveBayesClassifier(Classifier):
    """Estimate class likelihoods assuming conditionally independent features."""

    def __init__(self, alpha: float = 1.0) -> None:
        """Set additive smoothing; larger alpha smooths word likelihoods more."""
        self._model: MultinomialNB = MultinomialNB(alpha=alpha)

    @override
    def fit(self, features: csr_matrix, labels: list[str]) -> None:
        """Learn class priors and feature likelihoods from training data only."""
        _ = self._model.fit(features, labels)

    @override
    def predict(self, features: csr_matrix) -> list[str]:
        """Predict labels in input order; fitting must have completed first."""
        return cast(list[str], self._model.predict(features).tolist())
