# Fake and Real News Detection

Python environment for comparing text classification models on the supplied news datasets.
Data cleaning, dataset splitting, text features and validation model comparison are implemented.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the project root:

```sh
uv sync --locked
```

The project uses Python 3.12 (recorded in `.python-version`). uv creates `.venv`
and installs the versions recorded in `uv.lock`.

## Dependencies

- pandas: data loading and preparation
- Pydantic: validated article and cleaning-result models
- scikit-learn: text features, classifiers, and evaluation
- matplotlib: plots and confusion matrices
- Ruff (development): linting and formatting

Run commands in the environment with `uv run`, or activate it:

```sh
source .venv/bin/activate
```

Check formatting and linting with:

```sh
uv run ruff check .
uv run ruff format --check .
```

## Files

- `data/`: supplied CSV datasets and assignment brief
- `src/ml/`: text loading, embedding strategies and classifier implementations
- `pyproject.toml`: project metadata and dependencies
- `uv.lock`: exact dependency versions for reproducible installation

## Clean the data

```sh
uv run python scripts/clean_data.py
```

Edit the paths and function calls directly in the script to experiment.
It reads `data/`, prints cleaning and split counts, and writes `train.csv`,
`validation.csv`, and `test.csv` to `data/processed/`. These files are replaced
on subsequent runs. Uncomment `save_cleaning_result` to also save the cleaning outputs.

`DatasetSplitter.split` uses a stratified 70%/15%/15% split with seed 42,
preserving approximate fake/real proportions. It operates on cleaned records
before text feature extraction. Fit TF-IDF on training data only; use validation
for model selection and reserve test data for final evaluation.

Saving writes `cleaned.csv`, `excluded.csv` (with exclusion reasons), and
`summary.json`. Generated files are replaced on subsequent runs; source CSVs
are preserved. Both title and body are required so later input comparisons
can use the same articles.

Identity checks normalize Unicode, case and whitespace without changing the
saved article text. Identical normalized title/body pairs are deduplicated,
keeping the first occurrence. No conflicting labels were found in the supplied
dataset; the cleaner does not check for label conflicts. Sharing only a title or only a body does not
trigger removal. Edited copies can therefore remain across future dataset
splits; there is no grouping or similarity detection.
Do not use `subject`, `label`, or `source_row` as text features.

Cleaning is separated into `models.py` (validated records), `clean.py`
(`DataCleaner` classmethods), and `csv_utils.py` (CSV and JSON functions).

## Create text features

```sh
uv run python scripts/data_embedding.py
```

Edit `text_strategy` to choose body-only or combined title/body input.
`DataEmbedding` is the abstract parent in `src/ml/data_embedding/base.py`.
`TF_IDF` and `BagOfWords` implement it, and `DataEmbeddingFactory.create` selects an encoder
using `EmbeddingStrategy`. Other encoders can be added as child classes later.
Each instance keeps its fitted state. The script calls `fit_transform` on training text and
only `transform` on validation text, then prints the sparse matrix dimensions.
The test set is not loaded. Features remain in memory for now.

Set `embedding_strategy` to `EmbeddingStrategy.BAG_OF_WORDS` to use raw term
counts instead of TF-IDF weights. Both default to at most 50,000 vocabulary
terms and individual words, keeping their initial comparison consistent.

## Compare classifiers

```sh
uv run python scripts/compare_models.py
```

Edit `text_strategy` directly in the script. It compares both TF-IDF and Bag of
Words, fitting each encoder on training text and transforming validation text.
For each representation, it trains Multinomial Naive Bayes, logistic regression
and linear SVM on identical features, giving six comparisons. It prints
validation accuracy, macro F1, fake-class precision/recall, training time and a
majority-class accuracy baseline. The test set is not loaded.

`src/ml/classifiers/` contains the abstract `Classifier`, three child classes,
and `ClassifierFactory`. The factory accepts only the strategy. Model settings
such as smoothing, regularization and class weights belong on the child classes.
Defaults use no class balancing; logistic regression and linear SVM also accept
`class_weight="balanced"` when instantiated directly. All current embedding
strategies produce nonnegative features suitable for Multinomial Naive Bayes.

## Plot the selected model's confusion matrix

```sh
uv run python scripts/confusion_matrix.py
```

Edit the three strategies directly in the script. Defaults are body-only text,
Bag of Words, and logistic regression. The encoder and model fit on training
data only; predictions use validation data. `ConfusionMatrixPlotter` saves the
chart under `outputs/plots/validation_confusion_matrix.png`. Rows show actual
labels and columns show predictions, both in fake/real order. The test set is
not loaded.

## Final test evaluation

The selected configuration is body-only text, Bag of Words (50,000 vocabulary
terms, individual words), and logistic regression (alpha=1, max_iter=1000,
no class balancing, random_state=42). It was selected using validation results.

```sh
uv run python scripts/evaluate_test.py
```

This fits the frozen configuration on the original training split only and
evaluates the test split. It writes metrics and configuration to
`outputs/test_results.json` and a confusion matrix to
`outputs/plots/test_confusion_matrix.png`. Do not use these test results for
further tuning or model selection.
