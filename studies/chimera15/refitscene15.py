"""Extend the compact local refit with six shared-scene fits, without grid dependencies."""

from pathlib import Path

import numpy as np
import pandas as pd
from checkend15 import ending
from integrate15 import combine, offset
from repeatscene15 import SEEDS as FRESH
from scene15 import SEEDS, main
from sixscene15 import update
from swing15 import DEST, load_forecasts, weights


def verify(fine=None):
    d, y, m = load_forecasts()
    ref = m["candidate"]
    p = ref["endpoint"].astype(float)
    original = p[:, [0, 2]].sum(1) / p[:, :3].sum(1)
    with np.load(DEST / "refit.npz") as z:
        q = offset((original + z["change"].mean(0)) / 2, 0.1)
        side = offset(0.75 * ref["direction"][:, 1].astype(float) + 0.25 * z["side"].mean(0), 0.15)
    initial = ending(combine(p, q, side, 1), offset(p[:, 3:].sum(1), 0.2))
    a = np.load(DEST / "refitscene-marginal.npy") if fine is None else fine
    assert a.shape == (6, len(d), 3)
    np.testing.assert_allclose(a.sum(2), 1, atol=1e-5)
    out = update(initial, a[:, :, [0, 2]].sum(2))
    valid = y < 3
    prob = out[:, [0, 2]].sum(1) / out[:, :3].sum(1)
    endpoint = weights(d) @ np.square(out - np.eye(5)[y]).sum(1)
    change = weights(d[valid]) @ np.square(prob[valid] - (y[valid] != 1))
    root = Path(__file__).resolve().parent / "development"
    for name, value in [("endpoint", endpoint), ("change", change)]:
        if fine is None:
            df = pd.read_csv(root / f"sixscene_{name}.csv").query("recipe=='six'")
            if name == "endpoint":
                df = df.query("control_name=='pool18'")
        else:
            df = pd.read_csv(root / ("equal_endpoint.csv" if name == "endpoint" else "equal_binary.csv")).query(
                "recipe=='partial' and block=='six'"
            )
            if name == "change":
                df = df.query("task=='blend'")
        assert len(df) == 1
        expected = df.iloc[0]["candidate" if name == "endpoint" else "brier"]
        print(name, value, expected, flush=True)
        np.testing.assert_allclose(value, expected, atol=1e-7, rtol=0)
    return out


if __name__ == "__main__":
    main("refitscene", ("marginal",), (*SEEDS, *FRESH))
    verify()
