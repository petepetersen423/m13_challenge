# Module 13 Challenge
### Pete Petersen
### April 20, 2022

Binary classifier that predicts whether an applicant funded by Alphabet Soup, a venture capital firm, will be successful. The notebook prepares the applicant data, trains a baseline neural network and two alternatives, and compares them against simpler reference models.

Everything is in [`GC_venture_funding_with_deep_learning.ipynb`](GC_venture_funding_with_deep_learning.ipynb).

## Results

Test-set results (8,575 held-out applicants), from the committed run:

| Model | Test accuracy | 95% interval | ROC AUC |
|---|---|---|---|
| Majority class | 53.2% | 52.2 – 54.3% | 0.500 |
| Logistic regression | 72.3% | 71.3 – 73.2% | 0.761 |
| Gradient boosting | 72.8% | 71.8 – 73.7% | 0.785 |
| Original network (32 → 16, ReLU) | 72.8% | 71.9 – 73.8% | 0.784 |
| Alternative 1 (128 → 64, dropout) | 72.9% | 72.0 – 73.9% | 0.787 |
| Alternative 2 (64 → 32 → 16, tanh) | 72.9% | 72.0 – 73.9% | 0.786 |

The three networks differ by 0.07 percentage points, far inside the ±0.9 point interval on each, so the optimization attempts did not produce a measurable improvement. Logistic regression and gradient boosting land in the same range, which points to the features rather than the model as the limit.

## Setup

Install [uv](https://docs.astral.sh/uv/), then from the repo root:

```bash
uv sync
```

## Run the notebook

Interactively:

```bash
uv run jupyter lab GC_venture_funding_with_deep_learning.ipynb
```

Or execute it in place (about 20 seconds):

```bash
uv run jupyter nbconvert --to notebook --execute --inplace GC_venture_funding_with_deep_learning.ipynb
```

Running it rewrites the three saved models: `AlphabetSoup.h5`, `AlphabetSoup_nn_a1.h5`, and `AlphabetSoup_nn_a2.h5`.

## Stack

Dependencies are managed with uv in `pyproject.toml` and pinned in `uv.lock`.

| Package | Role |
|---|---|
| [Polars](https://pola.rs) | Loading and transforming the data |
| [scikit-learn](https://scikit-learn.org) | Splitting, encoding, scaling, reference models, metrics |
| [Keras 3](https://keras.io) on [JAX](https://docs.jax.dev) | Neural networks |
| Matplotlib | Training curves and charts |
| h5py | HDF5 model files |

## Hardware

Training runs on the CPU. The notebook was developed on an Apple M2 Pro (19-core GPU), where the CPU is faster than the GPU for a network this small; the notebook's *Environment and hardware* section has the measurements.

To train on an Apple GPU anyway, use the PyTorch backend, which runs on Metal (MPS) by default:

```bash
KERAS_BACKEND=torch uv run --with torch jupyter lab
```
