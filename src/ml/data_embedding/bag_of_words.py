"""Bag of Words implementation of the text embedding interface."""

from typing import cast, override

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from src.ml.data_embedding.base import DataEmbedding


class BagOfWords(DataEmbedding):
    """Represent each article as counts of vocabulary terms.

    Each matrix row is an article and each column is a word or word sequence.
    For vocabulary [apple, banana], "apple apple banana" becomes [2, 1].
    Unlike TF-IDF, counts are not IDF-weighted or length-normalized.

    Learn the vocabulary from training articles only. Validation and test text
    reuse that vocabulary; unseen terms are ignored. The sparse output stores
    nonzero counts rather than a dense matrix containing mostly zeros.
    """

    def __init__(
        self,
        max_features: int | None = 50_000,
        ngram_range: tuple[int, int] = (1, 1),
    ) -> None:
        """Set the vocabulary limit and minimum/maximum word-sequence lengths."""
        self._vectorizer: CountVectorizer = CountVectorizer(
            max_features=max_features, ngram_range=ngram_range
        )

    @override
    def fit_transform(self, training_texts: list[str]) -> csr_matrix:
        """Learn the training vocabulary and return each article's term counts."""
        # sklearn's stubs leave some method parameters unspecified.
        return cast(
            csr_matrix,
            self._vectorizer.fit_transform(training_texts),  # pyright: ignore[reportUnknownMemberType]
        )

    @override
    def transform(self, texts: list[str]) -> csr_matrix:
        """Count known terms without changing the training vocabulary.

        Raises sklearn's NotFittedError if fit_transform has not been called.
        """
        return cast(
            csr_matrix,
            self._vectorizer.transform(texts),  # pyright: ignore[reportUnknownMemberType]
        )
