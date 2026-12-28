# OutlierScaler

Use [distfit](https://pypi.org/project/distfit/) to fit candidate distributions to numeric features and soften or clip observations in the tails.

## How to use it

The model estimates cutoffs on the training frame. Per-column overrides can restrict candidate distributions or skip identifiers. Inspect summary_list before interpreting results. A poor fit can hide meaningful extremes.

## Reproduce the example

Use Python 3.11 in a fresh virtual environment. All inputs are synthetic.

```sh
python -m pip install -r requirements.txt
python example.py
python -m pytest -q
```

The demo inserts two extreme observations into Gaussian noise. A second test checks that new extremes are bounded while an excluded key column stays unchanged.

[Implementation](scaler.py) · [Example](example.py) · [Tests](test_transformer.py)

## Scope

Standalone research code adapted from a larger Python workflow. The tests cover the cases above. The implementation retains the original Polish technical notes.

Arkadiusz Pajda · BSD-3-Clause
