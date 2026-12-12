"""CSV input and output kept separate from cleaning rules."""

import csv
import json
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel

from src.data_process.models import (
    Article,
    CleaningResult,
    DatasetSplit,
    ExcludedArticle,
    Label,
)


def read_articles(path: Path, label: Label) -> list[Article]:
    """Read UTF-8 CSV records, rejecting unexpected columns or malformed rows."""
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader: csv.DictReader[str] = csv.DictReader(handle)
        expected: set[str] = {"title", "text", "subject", "date"}
        if reader.fieldnames is None or set(reader.fieldnames) != expected:
            raise ValueError(f"{path}: expected columns {sorted(expected)}")
        return [
            parse_row(row, label, number, path)
            for number, row in enumerate(reader, start=2)
        ]


def parse_row(
    row: Mapping[str, object], label: Label, number: int, path: Path
) -> Article:
    """Validate raw CSV values, including missing fields and surplus-field lists."""
    values: dict[str, str] = {}
    key: str
    value: object
    for key, value in row.items():
        if not isinstance(value, str):
            raise TypeError(f"{path}: malformed CSV record {number}")
        values[key] = value.strip()
    return Article.model_validate({**values, "label": label, "source_row": number})


def save_cleaning_result(result: CleaningResult, directory: Path) -> None:
    """Replace generated CSVs and the JSON summary in the destination."""
    directory.mkdir(parents=True, exist_ok=True)
    write_csv(directory / "cleaned.csv", result.cleaned, Article)
    write_csv(directory / "excluded.csv", result.excluded, ExcludedArticle)
    report: str = json.dumps(result.summarize(), indent=2) + "\n"
    _ = (directory / "summary.json").write_text(report, encoding="utf-8")


def save_dataset_split(split: DatasetSplit, directory: Path) -> None:
    """Write train.csv, validation.csv and test.csv, replacing previous splits."""
    directory.mkdir(parents=True, exist_ok=True)
    name: str
    articles: list[Article]
    for name, articles in (
        ("train", split.train),
        ("validation", split.validation),
        ("test", split.test),
    ):
        write_csv(directory / f"{name}.csv", articles, Article)


def write_csv[T: BaseModel](path: Path, records: list[T], schema: type[T]) -> None:
    """Serialize validated models, including headers for empty outputs."""
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer: csv.DictWriter[str] = csv.DictWriter(
            handle, fieldnames=list(schema.model_fields)
        )
        writer.writeheader()
        writer.writerows(record.model_dump(mode="json") for record in records)
