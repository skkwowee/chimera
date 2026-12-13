"""Check CPU replay output against captured GPU outputs. No fresh performance claim."""

import numpy as np
import pandas as pd
from offline import predict
from train import ROOT


def main():
    with np.load(ROOT / "refit/check.npz") as z:
        ix = z["idx"]
        reference = z["p"].reshape(-1, 3, 54).mean(1)
    d = pd.read_csv(ROOT / "rows.csv").iloc[ix]
    h = np.load(ROOT / "history.npy", mmap_mode="r")[ix]
    p = predict(h, d.seconds.values, d["map"].values)
    q = np.column_stack([p["win"], p["behavior"].reshape(len(ix), -1), p["balance"]])
    keep = np.isfinite(q)
    assert np.isnan(p["behavior"]).all(-1).tolist() == (h[:, -1, :, 5] <= 0).tolist()
    assert np.isfinite(p["win"]).all() and np.isfinite(p["balance"]).all()
    np.testing.assert_allclose(q[keep], reference[keep], atol=2e-6, rtol=0)
    with np.load(ROOT / "refit/endpoint_check.npz") as z:
        idx = z["idx"]
        sample = pd.read_csv(ROOT / "rows.csv").iloc[idx]
        inputs = np.load(ROOT / "history.npy", mmap_mode="r")[idx]
        forecast = predict(inputs, sample.seconds.values, sample["map"].values)["endpoint"]
        np.testing.assert_allclose(forecast, z["p"], atol=2e-6, rtol=0)
        print("endpoint maximum absolute difference", abs(forecast - z["p"]).max())
    print("max absolute difference", abs(q[keep] - reference[keep]).max())


if __name__ == "__main__":
    main()
