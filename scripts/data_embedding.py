"""Fit a text encoder on training articles and transform validation articles."""

import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scipy.sparse import csr_matrix

from src.ml.data_embedding import (
    DataEmbedding,
    DataEmbeddingFactory,
    EmbeddingStrategy,
)
from src.ml.load_data import DataLoader, TextStrategy

data_dir: Path = PROJECT_ROOT / "data" / "processed"
text_strategy: TextStrategy = TextStrategy.COMBINE  # Or TextStrategy.BODY_ONLY.
embedding_strategy: EmbeddingStrategy = EmbeddingStrategy.TF_IDF  # Or BAG_OF_WORDS.

train_texts: list[str]
train_labels: list[str]
train_texts, train_labels = DataLoader.load_data(data_dir / "train.csv", text_strategy)

validation_texts: list[str]
validation_labels: list[str]
validation_texts, validation_labels = DataLoader.load_data(
    data_dir / "validation.csv", text_strategy
)

embedding: DataEmbedding = DataEmbeddingFactory.create(strategy=embedding_strategy)

# Learn vocabulary (and IDF weights for TF-IDF) from training data only.
train_features: csr_matrix = embedding.fit_transform(train_texts)
# Reuse the fitted encoder; never fit on validation or test data.
validation_features: csr_matrix = embedding.transform(validation_texts)

print(f"Text strategy: {text_strategy.value}")
print(f"Embedding strategy: {embedding_strategy.value}")
print(f"Training features (articles, vocabulary): {train_features.shape}")
print(f"Validation features (articles, vocabulary): {validation_features.shape}")
