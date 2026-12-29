import numpy as np
import pandas as pd
from scaler import OutlierScaler

rng = np.random.default_rng(42)
X = pd.DataFrame({"value": np.r_[rng.normal(size=500), -90.0, 90.0]})
model = OutlierScaler(distr_list=["norm", "t"], random_state=42, verbose=False)
out = model.fit_transform(X)
print(out.describe())
assert out.shape == X.shape and np.isfinite(out.to_numpy()).all()
assert out.value.abs().max() < 90
