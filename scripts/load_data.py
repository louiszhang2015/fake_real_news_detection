"""Try the data loader by editing the CSV path and text strategy below."""

import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.ml.load_data import DataLoader, TextStrategy

csv_path: Path = PROJECT_ROOT / "data" / "processed" / "train.csv"
strategy: TextStrategy = TextStrategy.COMBINE  # Or TextStrategy.BODY_ONLY.

texts: list[str]
labels: list[str]
texts, labels = DataLoader.load_data(csv_path, strategy)

print(f"Strategy: {strategy.value}")
print(f"Loaded articles: {len(texts)}")
print(f"Fake: {labels.count('fake')}, real: {labels.count('real')}")

