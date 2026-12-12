"""Clean the source CSVs and save reproducible train/validation/test splits."""

import sys
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data_process.clean import DataCleaner
from src.data_process.csv_utils import read_articles, save_dataset_split
from src.data_process.models import Article, CleaningResult, DatasetSplit, Label
from src.data_process.split import DatasetSplitter

input_dir: Path = PROJECT_ROOT / "data"
output_dir: Path = input_dir / "processed"

fake_articles: list[Article] = read_articles(input_dir / "Fake.csv", Label.FAKE)
real_articles: list[Article] = read_articles(input_dir / "True.csv", Label.REAL)
print(f"Fake records: {len(fake_articles)}")
print(f"Real records: {len(real_articles)}")

articles: list[Article] = fake_articles + real_articles
result: CleaningResult = DataCleaner.clean(articles)
print(result.summarize())

# Keep the seed fixed so all model comparisons use the same articles.
split: DatasetSplit = DatasetSplitter.split(result.cleaned, random_state=42)
print(split.summarize())
save_dataset_split(split, output_dir)

# Uncomment to also save cleaned records, exclusions, and the cleaning summary.
# from src.data_process.csv_utils import save_cleaning_result
# save_cleaning_result(result, output_dir)
