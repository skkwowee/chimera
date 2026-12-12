# Chimera 09 offline expansion predictor

Unzip into one directory and run from there using Python 3.12 with NumPy. The bundle needs no GPU, network, PyTorch or additional weights.

```sh
python portable.py example.npz
```

The included single-window example prints about 0.919206. It is the first recorded window in the replication cache, selected by row order. The output estimates the probability that mean horizontal separation among currently active teammates grows by more than 100 game units within the five-second forecast, measured at the horizon. The replay convention holds the last observed living position after a departure or round end.

```python
import numpy as np
from portable import forecast

with np.load("example.npz", allow_pickle=False) as sample:
    probabilities = forecast(**dict(sample))
```

Supply these NumPy arrays with one entry per window.

- `history` has shape (N, 9, 5, 3). The nine half-second frames cover the last four seconds, ending at the prediction tick. Keep player slots stable within the window. Each slot contains X and Y in raw game units and a living flag of 0 or 1. All entries must be finite. Inactive slots can be filled with zeros. Two or more players must be alive throughout.
- `side` is 0 for T or 1 for CT.
- `seconds` is an even integer from 4 through 30 after freeze end.
- `map_name` is a string array. The predictor has dedicated outputs for de_mirage, de_inferno, de_dust2 and de_ancient. Other names use a shared output.

The 15 trained models vote by averaging probabilities. On 23 series previously unused for expansion, this average scored .159397 Brier versus .161122 for an equally sized distance-only control. The registered research comparison averaged scores of five groups of three models, giving .159875 versus .161483. Keep the two summaries separate. The standalone implementation matched all 70,430 group-level predictions within 0.00000021. The 23 series may share teams and tournaments. Tests excluding both maps and events showed weaker transfer for motion features. Use the predictor for offline replay research. It assumes spectator access and does not establish tactical quality or the effect of changing player actions.
