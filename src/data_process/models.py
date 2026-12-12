"""Validated records and results for source-data cleaning."""

from enum import StrEnum

from pydantic import BaseModel


class Label(StrEnum):
    """Classification labels supplied by source filenames."""

    FAKE = "fake"
    REAL = "real"


class ExclusionReason(StrEnum):
    """Auditable reasons for excluding a source record."""

    EMPTY = "empty_rows"
    INCOMPLETE = "missing_title_or_text"
    DUPLICATE = "duplicate_rows"


class Article(BaseModel, frozen=True, strict=True):
    """Source article; source_row counts CSV records including the header."""

    title: str
    text: str
    subject: str
    date: str
    label: Label
    source_row: int


class ExcludedArticle(Article, frozen=True):
    """Source article preserved for review with an exclusion reason."""

    reason: ExclusionReason


class CleaningResult(BaseModel):
    """Cleaning outputs independent of file handling."""

    cleaned: list[Article]
    excluded: list[ExcludedArticle]

    def summarize(self) -> dict[str, int]:
        """Derive audit counts from the output records rather than mutable counters."""
        counts: dict[str, int] = {
            reason.value: sum(row.reason == reason for row in self.excluded)
            for reason in ExclusionReason
        }
        return {
            "input_rows": len(self.cleaned) + len(self.excluded),
            **counts,
            "retained_rows": len(self.cleaned),
            "retained_fake": sum(row.label == Label.FAKE for row in self.cleaned),
            "retained_real": sum(row.label == Label.REAL for row in self.cleaned),
        }


class DatasetSplit(BaseModel):
    """Article records reserved for training, validation and final evaluation."""

    train: list[Article]
    validation: list[Article]
    test: list[Article]

    def summarize(self) -> dict[str, dict[str, int]]:
        """Return the total and per-label counts for each split."""
        return {
            name: {
                "total": len(articles),
                "fake": sum(article.label == Label.FAKE for article in articles),
                "real": sum(article.label == Label.REAL for article in articles),
            }
            for name, articles in (
                ("train", self.train),
                ("validation", self.validation),
                ("test", self.test),
            )
        }
