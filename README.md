# Fake and Real News Detection

Compare Naive Bayes, logistic regression and linear SVM using Bag of Words and
TF-IDF. The selected model uses combined title/body text, Bag of Words and linear SVM.

## Project structure

```text
data/                       Source CSVs; processed splits in data/processed/
src/data_process/           Data validation, cleaning and stratified splitting
src/ml/
    load_data.py            Body-only or combined title/body input
    data_embedding/         Bag of Words and TF-IDF implementations and factory
    classifiers/            Classifier implementations and factory
    confusion_matrix.py     Confusion matrix plotting
scripts/                    Runnable experiments
tests/                      Minimal utility tests
outputs/                    Evaluation results and plots
pyproject.toml              Dependencies and project configuration
uv.lock                     Locked dependency versions
```

## Setup and run

Install uv (macOS/Linux), then restart your terminal:

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

From the project root, install dependencies and activate the Python 3.12 environment:

```sh
uv sync --locked
source .venv/bin/activate
```

Run in order:

```sh
python scripts/clean_data.py       # Clean data and save 70/15/15 splits
python scripts/compare_models.py   # Compare six configurations on validation data
python scripts/evaluate_test.py    # Evaluate selected model and save test results/plot
```

Results are saved under `outputs/`. Setup takes roughly 1–3 minutes; the experiments
should run in under a minute on a typical laptop, without a GPU.

Leave the environment with `deactivate`.

## Tests

```sh
uv run python -m unittest discover -s tests
```
