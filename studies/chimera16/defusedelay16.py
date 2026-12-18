"""Frozen postplant diagnostic for lost access to the planted objective."""

import numpy as np
import pandas as pd
from escapescore16 import GROUP, health
from history16 import DEST, OUT, development, load_forecasts
from order16 import sequence
from routescore16 import forecast


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    h = development()[1]
    nav = np.load(OUT / "approachray-local.npz")
    planted = nav["ix"]
    active = np.load(DEST / "observed_local.npy", mmap_mode="r")[:, -1, 5:, 3] > 0
    live = h[:, -1, 5:, 5] > 0
    keep = (planted < n) & (live[planted].sum(1) >= 2) & ~active[planted].any(1)
    ix = planted[keep]
    assert (h[ix, -1, 0, 13] > 0).all()
    ct = live[ix]
    length = nav["length"][keep]
    kit = np.load(OUT / "kits-local.npy")[ix, -1, 5:] > 0
    when = np.load(OUT / "outcomes-local.npz")["when"][ix]
    t = np.where(when > 0, when, 999)
    first = t == t.min(1, keepdims=True)
    loss = first[:, 5:] & (first.sum(1) == 1)[:, None]
    assert not loss[~ct].any()
    win = dev.win.to_numpy()[ix]
    rows = []
    for split in ("maps", "teams"):
        q = health(split)
        p = forecast(split, {"hp": q}, np.arange(n), np.eye(8)[sequence()[:n]])[0]["hp"][ix]
        mass = q[ix][:, GROUP[1]].sum(1)
        joint = np.load(OUT / f"fallcredit-{split}-local.npz")["joint"][ix, 0].sum(1)
        share = joint / joint.sum(1, keepdims=True)
        assert not share[~ct].any()
        for name, cost in [("route", length / 250), ("kit_route", length / 250 + np.where(kit, 5, 10))]:
            times = np.where(ct, cost, np.inf)
            backup = np.sort(times, 1)[:, 1]
            delay = np.maximum(backup[:, None] - times, 0)
            assert np.isfinite(delay).all()
            mean = delay.sum(1) / ct.sum(1)
            predicted = (delay * share).sum(1)
            realized = (delay * loss).sum(1)
            for label, flag in [
                ("all", ct.any(1)),
                ("unique_lead", delay.max(1) >= 2),
                ("loss_lead", realized >= 2),
                ("loss_other", (delay.max(1) >= 2) & loss.any(1) & (realized == 0)),
            ]:
                if not flag.any():
                    continue
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        group=label,
                        windows=flag.sum(),
                        series=dev.series.iloc[ix[flag]].nunique(),
                        ct_first=loss[flag].sum(),
                        predicted_seconds=(mass * predicted)[flag].mean(),
                        uniform_seconds=(mass * mean)[flag].mean(),
                        observed_seconds=realized[flag].mean(),
                        mse=((mass * predicted - realized)[flag] ** 2).mean(),
                        uniform_mse=((mass * mean - realized)[flag] ** 2).mean(),
                        t_win=win[flag].mean(),
                        t_pred=p[flag].mean(),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "defusedelay.csv", index=False)


if __name__ == "__main__":
    main()
