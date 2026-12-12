"""TF-IDF implementation of the text embedding interface."""

from typing import cast, override

from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

from src.ml.data_embedding.base import DataEmbedding


class TF_IDF(DataEmbedding):
    """Represent articles using term frequency times inverse document frequency.

    TF-IDF turns each article into a numerical vector, with one column per vocabulary term.

    It combines:
    - TF — term frequency: how often a word appears in that article.
    - IDF — inverse document frequency: how uncommon the word is across training articles.
    A word gets more weight when it appears frequently in one article but in relatively few others. 
    For example, “the” usually has lower IDF than “referendum.”
    The resulting article vectors are normalized to reduce the effect of article length.
    """

    def __init__(
        self,
        max_features: int | None = 50_000,
        ngram_range: tuple[int, int] = (1, 1),
    ) -> None:
        """Set the vocabulary limit and minimum/maximum word-sequence lengths."""
        self._vectorizer: TfidfVectorizer = TfidfVectorizer(
            max_features=max_features, ngram_range=ngram_range
        )

    @override
    def fit_transform(self, training_texts: list[str]) -> csr_matrix:
        """Learn vocabulary and IDF weights from training text and encode it."""
        # sklearn's stubs leave some method parameters unspecified.
        return cast(
            csr_matrix,
            self._vectorizer.fit_transform(training_texts),  # pyright: ignore[reportUnknownMemberType]
        )

    @override
    def transform(self, texts: list[str]) -> csr_matrix:
        """Use training vocabulary and weights; unseen words are ignored.

        Raises sklearn's NotFittedError if fit_transform has not been called.
        """
        return cast(
            csr_matrix,
            self._vectorizer.transform(texts),  # pyright: ignore[reportUnknownMemberType]
        )
