"""Construct classifiers by strategy without exposing model-specific settings."""

from enum import StrEnum

from src.ml.classifiers.base import Classifier
from src.ml.classifiers.linear_svm import LinearSVMClassifier
from src.ml.classifiers.logistic_regression import LogisticRegressionClassifier
from src.ml.classifiers.naive_bayes import NaiveBayesClassifier


class ClassifierStrategy(StrEnum):
    """Supported classifiers for the validation comparison."""

    NAIVE_BAYES = "naive_bayes"
    LOGISTIC_REGRESSION = "logistic_regression"
    LINEAR_SVM = "linear_svm"


class ClassifierFactory:
    """Create a fresh, unfitted classifier using its implementation's defaults."""

    @classmethod
    def create(cls, strategy: ClassifierStrategy) -> Classifier:
        """Select the implementation; custom settings belong on child classes."""
        strategy = ClassifierStrategy(strategy)
        match strategy:
            case ClassifierStrategy.NAIVE_BAYES:
                return NaiveBayesClassifier()
            case ClassifierStrategy.LOGISTIC_REGRESSION:
                return LogisticRegressionClassifier()
            case ClassifierStrategy.LINEAR_SVM:
                return LinearSVMClassifier()
