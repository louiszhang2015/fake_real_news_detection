import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data_process.csv_utils import read_articles, write_csv
from src.data_process.models import Article, Label
from src.ml.load_data import DataLoader, TextStrategy


class UtilityTests(unittest.TestCase):
    """Cover CSV parsing, malformed input and model-input preparation."""

    def test_read_articles_preserves_multiline_text_and_assigns_label(self) -> None:
        """Quoted newlines remain content; outer whitespace is trimmed."""
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "source.csv"
            _ = path.write_text(
                'title,text,subject,date\n" Headline "," First line\nSecond line ",News,2017\n',
                encoding="utf-8",
            )
            articles: list[Article] = read_articles(path, Label.FAKE)
        self.assertEqual(len(articles), 1)
        self.assertEqual(articles[0].title, "Headline")
        self.assertEqual(articles[0].text, "First line\nSecond line")
        self.assertEqual(articles[0].label, Label.FAKE)
        self.assertEqual(articles[0].source_row, 2)

    def test_read_articles_rejects_invalid_csv(self) -> None:
        """Unexpected columns, missing values and surplus fields fail explicitly."""
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "invalid.csv"
            _ = path.write_text("title,text\nHeadline,Body\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                _ = read_articles(path, Label.REAL)
            content: str
            for content in (
                "title,text,subject,date\nHeadline,Body,News\n",
                "title,text,subject,date\nHeadline,Body,News,2017,extra\n",
            ):
                with self.subTest(content=content):
                    _ = path.write_text(content, encoding="utf-8")
                    with self.assertRaises(TypeError):
                        _ = read_articles(path, Label.REAL)

    def test_written_articles_load_with_both_text_strategies(self) -> None:
        """CSV serialization preserves text and label order for both input choices."""
        articles: list[Article] = [
            Article(
                title="First",
                text="Body, with comma\nand newline",
                subject="News",
                date="2017",
                label=Label.FAKE,
                source_row=2,
            ),
            Article(
                title="Second",
                text="Other body",
                subject="worldnews",
                date="2017",
                label=Label.REAL,
                source_row=3,
            ),
        ]
        with TemporaryDirectory() as directory:
            path: Path = Path(directory) / "split.csv"
            write_csv(path, articles, Article)
            bodies: list[str]
            labels: list[str]
            bodies, labels = DataLoader.load_data(path, TextStrategy.BODY_ONLY)
            combined: list[str]
            combined_labels: list[str]
            combined, combined_labels = DataLoader.load_data(path, TextStrategy.COMBINE)
        self.assertEqual(bodies, [article.text for article in articles])
        self.assertEqual(
            combined, [f"{article.title}\n{article.text}" for article in articles]
        )
        self.assertEqual(labels, ["fake", "real"])
        self.assertEqual(combined_labels, labels)
