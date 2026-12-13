"""Evaluate the frozen configuration on test data without further model selection."""

import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scipy.sparse import csr_matrix
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.ml.classifiers import Classifier, ClassifierFactory, ClassifierStrategy
from src.ml.confusion_matrix import ConfusionMatrixPlotter
from src.ml.data_embedding import DataEmbedding, DataEmbeddingFactory, EmbeddingStrategy
from src.ml.load_data import DataLoader, TextStrategy

data_dir: Path = PROJECT_ROOT / "data" / "processed"
output_dir: Path = PROJECT_ROOT / "outputs"

# Frozen using validation results. Do not change these based on test performance.
text_strategy: TextStrategy = TextStrategy.COMBINE
embedding_strategy: EmbeddingStrategy = EmbeddingStrategy.BAG_OF_WORDS
classifier_strategy: ClassifierStrategy = ClassifierStrategy.LINEAR_SVM

train_texts: list[str]
train_labels: list[str]
train_texts, train_labels = DataLoader.load_data(data_dir / "train.csv", text_strategy)
test_texts: list[str]
test_labels: list[str]
test_texts, test_labels = DataLoader.load_data(data_dir / "test.csv", text_strategy)

# Keep the original training split; neither validation nor test data is fitted.
embedding: DataEmbedding = DataEmbeddingFactory.create(embedding_strategy)
train_features: csr_matrix = embedding.fit_transform(train_texts)
test_features: csr_matrix = embedding.transform(test_texts)
model: Classifier = ClassifierFactory.create(classifier_strategy)
model.fit(train_features, train_labels)
predictions: list[str] = model.predict(test_features)

majority_label: str = Counter(train_labels).most_common(1)[0][0]
baseline_predictions: list[str] = [majority_label] * len(test_labels)
metrics: dict[str, float] = {
    "accuracy": float(accuracy_score(test_labels, predictions)),
    "macro_f1": float(f1_score(test_labels, predictions, average="macro")),
    "fake_precision": float(
        precision_score(test_labels, predictions, pos_label="fake", zero_division=0)
    ),
    "fake_recall": float(
        recall_score(test_labels, predictions, pos_label="fake", zero_division=0)
    ),
    "majority_baseline_accuracy": float(
        accuracy_score(test_labels, baseline_predictions)
    ),
}
matrix: list[list[int]] = ConfusionMatrixPlotter.calculate(test_labels, predictions)
results: dict[str, object] = {
    "configuration": {
        "text_strategy": text_strategy.value,
        "embedding_strategy": embedding_strategy.value,
        "classifier_strategy": classifier_strategy.value,
        "max_features": 50_000,
        "ngram_range": [1, 1],
        "C": 1.0,
        "max_iter": 10_000,
        "dual": True,
        "class_weight": None,
        "random_state": 42,
    },
    "training_articles": len(train_labels),
    "test_articles": len(test_labels),
    "test_class_counts": dict(Counter(test_labels)),
    "metrics": metrics,
    "confusion_matrix_label_order": ["fake", "real"],
    "confusion_matrix_rows_actual_columns_predicted": matrix,
}
output_dir.mkdir(parents=True, exist_ok=True)
report: str = json.dumps(results, indent=2) + "\n"
_ = (output_dir / "test_results.json").write_text(report, encoding="utf-8")
plot_path: Path = ConfusionMatrixPlotter.plot(
    test_labels,
    predictions,
    output_dir / "plots" / "test_confusion_matrix.png",
    title="Test confusion matrix: linear SVM\nBag of Words | title + body",
)
print(report)
print(f"Saved plot: {plot_path}")
