"""Reproducible stratified splitting before fitting text features or models."""

from typing import cast

# sklearn's stubs do not preserve the element type of input lists.
from sklearn.model_selection import train_test_split  # pyright: ignore[reportUnknownVariableType]

from src.data_process.models import Article, DatasetSplit


class DatasetSplitter:
    """Divide cleaned articles into fixed 70/15/15 proportions."""

    @classmethod
    def split(cls, articles: list[Article], random_state: int = 42) -> DatasetSplit:
        """Split cleaned, deduplicated articles while preserving label proportions.

        Args:
            articles: Eligible articles after duplicate removal.
            random_state: Seed making the same ordered input reproducible.

        Returns:
            Training, validation and test records, with sizes rounded to integers.

        Raises:
            ValueError: There are too few records per class for stratification.
        """
        train: list[Article]
        held_out: list[Article]
        # Reserve 30% first; fit features and models only on the remaining 70%.
        # stratify preserves approximately same label proportions in each set
        train, held_out = cast(
            list[list[Article]],
            train_test_split(
                articles,
                test_size=0.30,
                stratify=[article.label for article in articles],
                random_state=random_state,
            ),
        )
        validation: list[Article]
        test: list[Article]
        # Half of the held-out 30% gives approximately 15% for each evaluation set.
        validation, test = cast(
            list[list[Article]],
            train_test_split(
                held_out,
                test_size=0.50,
                stratify=[article.label for article in held_out],
                random_state=random_state,
            ),
        )
        return DatasetSplit(train=train, validation=validation, test=test)
