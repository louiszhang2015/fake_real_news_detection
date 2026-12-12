"""Plot validation outcomes for a selected classifier and text representation."""

import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scipy.sparse import csr_matrix

from src.ml.classifiers import Classifier, ClassifierFactory, ClassifierStrategy
from src.ml.confusion_matrix import ConfusionMatrixPlotter
from src.ml.data_embedding import DataEmbedding, DataEmbeddingFactory, EmbeddingStrategy
from src.ml.load_data import DataLoader, TextStrategy

data_dir: Path = PROJECT_ROOT / "data" / "processed"
output_path: Path = (
    PROJECT_ROOT / "outputs" / "plots" / "validation_confusion_matrix.png"
)
text_strategy: TextStrategy = TextStrategy.BODY_ONLY
embedding_strategy: EmbeddingStrategy = EmbeddingStrategy.BAG_OF_WORDS
classifier_strategy: ClassifierStrategy = ClassifierStrategy.LOGISTIC_REGRESSION

train_texts: list[str]
train_labels: list[str]
train_texts, train_labels = DataLoader.load_data(data_dir / "train.csv", text_strategy)
validation_texts: list[str]
validation_labels: list[str]
validation_texts, validation_labels = DataLoader.load_data(
    data_dir / "validation.csv", text_strategy
)

# Fit both the encoder and classifier using training data only.
embedding: DataEmbedding = DataEmbeddingFactory.create(embedding_strategy)
train_features: csr_matrix = embedding.fit_transform(train_texts)
validation_features: csr_matrix = embedding.transform(validation_texts)
model: Classifier = ClassifierFactory.create(classifier_strategy)
model.fit(train_features, train_labels)
predictions: list[str] = model.predict(validation_features)

title: str = (
    f"Validation confusion matrix: {classifier_strategy.value}\n"
    + f"{embedding_strategy.value} | {text_strategy.value}"
)
saved_path: Path = ConfusionMatrixPlotter.plot(
    validation_labels, predictions, output_path, title
)
print("Rows = actual, columns = predicted; label order = [fake, real]")
print(ConfusionMatrixPlotter.calculate(validation_labels, predictions))
print(f"Saved plot: {saved_path}")
