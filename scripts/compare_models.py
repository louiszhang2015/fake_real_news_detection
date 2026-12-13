"""Compare both embedding strategies with all classifiers on validation data."""

import sys
from collections import Counter
from pathlib import Path
from time import perf_counter

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.ml.classifiers import Classifier, ClassifierFactory, ClassifierStrategy
from src.ml.data_embedding import DataEmbedding, DataEmbeddingFactory, EmbeddingStrategy
from src.ml.load_data import DataLoader, TextStrategy

data_dir: Path = PROJECT_ROOT / "data" / "processed"
text_strategy: TextStrategy = TextStrategy.COMBINE  # Or BODY_ONLY.

train_texts: list[str]
train_labels: list[str]
train_texts, train_labels = DataLoader.load_data(data_dir / "train.csv", text_strategy)
validation_texts: list[str]
validation_labels: list[str]
validation_texts, validation_labels = DataLoader.load_data(
    data_dir / "validation.csv", text_strategy
)

print(f"Text: {text_strategy.value}")
majority_label: str = Counter(train_labels).most_common(1)[0][0]
baseline_predictions: list[str] = [majority_label] * len(validation_labels)
print(
    f"Majority-class baseline accuracy: {accuracy_score(validation_labels, baseline_predictions):.4f}"
)

embedding_strategy: EmbeddingStrategy
for embedding_strategy in EmbeddingStrategy:
    print(f"\nEmbedding: {embedding_strategy.value}")
    # Fit each encoder once on training text and share its features across models.
    embedding: DataEmbedding = DataEmbeddingFactory.create(embedding_strategy)
    train_features: csr_matrix = embedding.fit_transform(train_texts)
    validation_features: csr_matrix = embedding.transform(validation_texts)
    print(
        f"{'Model':<22} {'Accuracy':>9} {'Macro F1':>9} {'Fake prec':>10} {'Fake recall':>11} {'Fit (s)':>9}"
    )

    strategy: ClassifierStrategy
    for strategy in ClassifierStrategy:
        model: Classifier = ClassifierFactory.create(strategy)
        start: float = perf_counter()
        model.fit(train_features, train_labels)
        fit_seconds: float = perf_counter() - start
        predictions: list[str] = model.predict(validation_features)
        accuracy: float = float(accuracy_score(validation_labels, predictions))
        macro_f1: float = float(
            f1_score(validation_labels, predictions, average="macro")
        )
        fake_precision: float = float(
            precision_score(
                validation_labels, predictions, pos_label="fake", zero_division=0
            )
        )
        fake_recall: float = float(
            recall_score(
                validation_labels, predictions, pos_label="fake", zero_division=0
            )
        )
        print(
            f"{strategy.value:<22} {accuracy:>9.4f} {macro_f1:>9.4f} "
            + f"{fake_precision:>10.4f} {fake_recall:>11.4f} {fit_seconds:>9.2f}"
        )
