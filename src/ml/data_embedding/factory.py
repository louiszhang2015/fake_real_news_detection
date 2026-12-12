"""Select a concrete encoder from the requested embedding strategy."""

from enum import StrEnum

from src.ml.data_embedding.bag_of_words import BagOfWords
from src.ml.data_embedding.base import DataEmbedding
from src.ml.data_embedding.tf_idf import TF_IDF


class EmbeddingStrategy(StrEnum):
    """Supported representations; extend when adding another encoder."""

    TF_IDF = "tf_idf"
    BAG_OF_WORDS = "bag_of_words"


class DataEmbeddingFactory:
    """Create independent encoder instances without fitting any data."""

    @classmethod
    def create(
        cls,
        strategy: EmbeddingStrategy = EmbeddingStrategy.TF_IDF,
    ) -> DataEmbedding:
        """Choose an encoder using its implementation's default configuration.

        Each call returns a fresh encoder. Fit it on training data and reuse
        that same instance to transform validation or test data.
        """
        match strategy:
            case EmbeddingStrategy.TF_IDF:
                return TF_IDF()
            case EmbeddingStrategy.BAG_OF_WORDS:
                return BagOfWords()
