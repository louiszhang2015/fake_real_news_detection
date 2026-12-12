# Fake and Real News Detection

Python environment for comparing text classification models on the supplied news datasets.
Model training and preprocessing are not implemented yet.

## Setup

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run from the project root:

```sh
uv sync --locked
```

The project uses Python 3.12 (recorded in `.python-version`). uv creates `.venv`
and installs the versions recorded in `uv.lock`.

## Dependencies

- pandas: data loading and preparation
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
- `src/model/`: existing placeholders for training and evaluation
- `pyproject.toml`: project metadata and dependencies
- `uv.lock`: exact dependency versions for reproducible installation
