"""Deterministic cleaning rules, independent of files and model fitting."""

import re
import unicodedata

from src.data_process.models import (
    Article,
    CleaningResult,
    ExcludedArticle,
    ExclusionReason,
)


class DataCleaner:
    """Remove incomplete records and duplicate title/body pairs."""

    @classmethod
    def clean(cls, articles: list[Article]) -> CleaningResult:
        """Filter incomplete records, then deduplicate normalized title/body pairs."""
        eligible: list[Article]
        excluded: list[ExcludedArticle]
        eligible, excluded = cls.filter_incomplete(articles)
        result: CleaningResult = cls.deduplicate(eligible)
        return CleaningResult(
            cleaned=result.cleaned, excluded=excluded + result.excluded
        )

    @classmethod
    def normalize(cls, value: str) -> str:
        """Normalize identity checks without altering saved text or punctuation.
        
        It normalizes a string so that visually or logically equivalent text compares as equal. It runs these steps, from the inside out:
        - unicodedata.normalize("NFKC", value) converts look-alike characters to a standard form. For example, full-width Ａ becomes A, ﬁ becomes fi, and a non-breaking space becomes a normal space.
        - re.sub(r's+', " ", ...) collapses any run of whitespace (spaces, tabs, newlines) into a single space.
        - .strip() removes leading and trailing whitespace.
        - .casefold() lowercases the text in an aggressive, Unicode-aware way (for example, German ß becomes ss).
        """
        return (
            re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value)).strip().casefold()
        )

    @classmethod
    def identity(cls, article: Article) -> tuple[str, str]:
        """Return the normalized title/body pair for duplicate checks."""
        return cls.normalize(article.title), cls.normalize(article.text)

    @classmethod
    def exclusion_reason(cls, article: Article) -> ExclusionReason | None:
        """Distinguish blank records from missing titles or article bodies."""
        if not any((article.title, article.text, article.subject, article.date)):
            return ExclusionReason.EMPTY
        if not article.title or not article.text:
            return ExclusionReason.INCOMPLETE
        return None

    @classmethod
    def exclude(cls, article: Article, reason: ExclusionReason) -> ExcludedArticle:
        """Preserve a source record with an explicit exclusion reason."""
        return ExcludedArticle.model_validate(
            {**article.model_dump(), "reason": reason}
        )

    @classmethod
    def filter_incomplete(
        cls, articles: list[Article]
    ) -> tuple[list[Article], list[ExcludedArticle]]:
        """Partition source records into eligible and incomplete articles."""
        eligible: list[Article] = []
        excluded: list[ExcludedArticle] = []
        article: Article
        for article in articles:
            reason: ExclusionReason | None = cls.exclusion_reason(article)
            if reason is None:
                eligible.append(article)
            else:
                excluded.append(cls.exclude(article, reason))
        return eligible, excluded

    @classmethod
    def deduplicate(cls, articles: list[Article]) -> CleaningResult:
        """Keep the first occurrence of each normalized title/body pair."""
        seen: set[tuple[str, str]] = set()
        result: CleaningResult = CleaningResult(cleaned=[], excluded=[])
        article: Article
        for article in articles:
            identity: tuple[str, str] = cls.identity(article)
            if identity in seen:
                result.excluded.append(cls.exclude(article, ExclusionReason.DUPLICATE))
            else:
                # Both title and body must match; sharing just one is not enough.
                seen.add(identity)
                result.cleaned.append(article)
        return result
