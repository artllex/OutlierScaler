import runpy
from pathlib import Path
import pandas as pd
import numpy as np


def test_example():
    runpy.run_path(str(Path(__file__).with_name("example.py")))


def test_skip_and_holdout():
    from scaler import OutlierScaler

    X = pd.DataFrame(
        {"x": np.random.default_rng(17).normal(size=300), "key": range(300)}
    )
    m = OutlierScaler(distr_list=["norm"], verbose=False)
    m.fit(X, columns={"key": {"skip": True}})
    test = pd.DataFrame({"x": [50.0, 0.0, -50.0], "key": [0, 10, 20]})
    out = m.transform(test)
    assert out.key.equals(test.key) and out.x.abs().max() < 50
    assert test.x.max() == 50
