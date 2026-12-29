# OutlierScaler

**[Original source · scaler.py](scaler.py)**

Use [distfit](https://pypi.org/project/distfit/) to fit candidate distributions to numeric features and soften or clip observations in the tails.

The linked file preserves the historical implementation, comments and any embedded examples unchanged. It may depend on the original project environment.

## Standalone example

The [adapted implementation and usage notes](examples/README.md) live separately in `examples/`. The dependency list, synthetic demo and tests in that directory apply to the adapted implementation.

```bash
cd examples
python -m pip install -r requirements.txt
python example.py
python -m pytest -q
```
