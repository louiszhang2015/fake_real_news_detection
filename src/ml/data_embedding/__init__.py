"""Text encoder interface, implementations and strategy factory."""

from src.ml.data_embedding.bag_of_words import BagOfWords
from src.ml.data_embedding.base import DataEmbedding
from src.ml.data_embedding.factory import DataEmbeddingFactory, EmbeddingStrategy
from src.ml.data_embedding.tf_idf import TF_IDF

__all__ = [
    "TF_IDF",
    "BagOfWords",
    "DataEmbedding",
    "DataEmbeddingFactory",
    "EmbeddingStrategy",
]
