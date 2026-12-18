"""Retrospective landing errors only. Never provide diagnostic positions to training."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    n = len(load_forecasts()[0])
    h = development()[1][:n]
    pred = np.load(OUT / "flightpath-local.npz")["position"][:n]
    obs = np.load(OUT / "flighttruth-local.npy")[:n]
    age = np.load(OUT / "flight-local.npy", mmap_mode="r")[:n, :, 0]
    ok = np.isfinite(obs).all(2)
    assert (age[ok] > 0).all()
    error = np.linalg.norm(pred - obs[:, :, None, :], axis=3)
    rows = []
    for group, m in dict(
        all=age > 0, early=(age > 0) & (age <= 40), middle=(age > 40) & (age <= 72), late=age > 72
    ).items():
        for k, name in enumerate(["current", "free", "bounce45", "bounce25"]):
            e = error[m & ok, k]
            rows.append(
                dict(
                    group=group,
                    model=name,
                    total=m.sum(),
                    observed=len(e),
                    median=np.median(e),
                    mean=e.mean(),
                    p90=np.quantile(e, 0.9),
                    within100=(e < 100).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "flightcheck.csv", index=False)
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    live = h[:, -1, :, 5] > 0
    coords = h[:, -1, :, :3].copy()
    coords[:, :, 2] += 36
    lag = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[:n, :, :, 1]
    hit = (lag > 0) & (lag <= 128)
    active = (age > 0)[:, :, None] & live[:, None, :] & rival
    records = []
    for k, method in enumerate(("current", "free", "bounce45", "bounce25")):
        dist = np.linalg.norm(coords[:, None] - pred[:, :, None, k], axis=-1)
        for cut in [200, 350, 500]:
            flag = active & (dist < cut)
            records.append(
                dict(
                    method=method,
                    cut=cut,
                    links=flag.sum(),
                    hits=hit[flag].sum(),
                    total=hit.sum(),
                    in_flight=hit[active].sum(),
                )
            )
    pd.DataFrame(records).to_csv(OUT / "flightlinks.csv", index=False)


if __name__ == "__main__":
    main()
