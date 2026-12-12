"""Load a prepared CSV split as model input text and matching labels."""

import csv
from enum import StrEnum
from pathlib import Path

from src.data_process.models import Label


class TextStrategy(StrEnum):
    """Supported choices of article fields used as text features."""

    BODY_ONLY = "body_only"
    COMBINE = "combine"


class DataLoader:
    """Load labelled CSV splits using selectable text input strategies."""

    @classmethod
    def prepare_text(cls, title: str, body: str, strategy: TextStrategy) -> str:
        """Select the body or join title and body with a newline separator."""
        strategy = TextStrategy(strategy)
        if strategy == TextStrategy.BODY_ONLY:
            return body
        return f"{title}\n{body}"

    @classmethod
    def load_data(
        cls, path: Path, strategy: TextStrategy = TextStrategy.COMBINE
    ) -> tuple[list[str], list[str]]:
        """Load train.csv, validation.csv or test.csv with the requested text input.

        Args:
            path: A prepared CSV containing title, text and label columns.
            strategy: BODY_ONLY uses text; COMBINE uses title followed by text.

        Returns:
            Parallel lists of input texts and fake/real labels in CSV order.

        Raises:
            ValueError: The CSV schema, a record, a label or the strategy is invalid.

        No vocabulary or text features are learned here. Metadata such as subject
        and source_row is ignored so it cannot become an accidental model feature.
        """
        strategy = TextStrategy(strategy)
        texts: list[str] = []
        labels: list[str] = []
        with path.open(encoding="utf-8-sig", newline="") as handle:
            reader = csv.reader(handle)
            header: list[str] | None = next(reader, None)
            if header is None or not {"title", "text", "label"}.issubset(header):
                raise ValueError(f"{path}: expected title, text and label columns")
            title_index: int = header.index("title")
            body_index: int = header.index("text")
            label_index: int = header.index("label")
            number: int
            row: list[str]
            for number, row in enumerate(reader, start=2):
                if len(row) != len(header):
                    raise ValueError(f"{path}: malformed CSV record {number}")
                texts.append(
                    cls.prepare_text(row[title_index], row[body_index], strategy)
                )
                labels.append(Label(row[label_index]).value)
        return texts, labels
