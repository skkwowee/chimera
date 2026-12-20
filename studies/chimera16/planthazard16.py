"""Discrete competing hazards from a single preplant snapshot, development only."""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from plantbridge16 import predict
from plantcall16 import features
from plantcompete16 import labels
from plantvision16 import cues


def limit(p, closed, mode):
    out = p.copy()
    if mode == "end":
        out[closed, 2] += out[closed, 0]
    if mode != "raw":
        out[closed, 0] = 0
        if mode == "ratio":
            out[closed] /= out[closed].sum(1, keepdims=True)
    return out


def forecast(x, clock, time, event, a, b):
    # A bin ends at the indicated second, including events on that tick.
    hazards = []
    for s in (5, 10, 15, 20):
        risk = a[time[a] > s - 5]
        target = np.where(time <= s, event, 0)
        assert np.array_equal(np.unique(target[risk]), [0, 1, 2])
        hazards.append(predict(x, target, risk, b))
    result = {}
    for mode in ("raw", "end", "ratio"):
        p = np.zeros((len(b), 3))
        p[:, 0] = 1
        for j, h in enumerate(hazards, 1):
            step = limit(h, clock[b] + 5 * j >= 115, mode)
            p[:, 1:] += p[:, 0:1] * step[:, 1:]
            p[:, 0] *= step[:, 0]
        result["hazard_" + mode] = p
    lab = np.where(time <= 20, event, 0)
    raw = predict(x, lab, a, b)
    result["direct"] = raw
    for mode in ("end", "ratio"):
        result["direct_" + mode] = limit(raw, clock[b] + 20 >= 115, mode)
    # Supply the same clock thresholds to a single direct classifier.
    z = np.c_[x, clock[:, None] + np.arange(5, 21, 5) >= 115]
    alt = predict(z, lab, a, b)
    result["clock"] = alt
    result["clock_end"] = limit(alt, clock[b] + 20 >= 115, "end")
    return result


def main():
    d, h, _, _ = development()
    ix, _, xs = features(d, h)
    x = np.c_[xs["full"], cues(d, h, ix)["team"]]
    clock = d.seconds.to_numpy()[ix]
    delay = np.load(OUT / "plantregion-local.npz")["delay"][ix]
    stop = round_limits(d)[ix] / 64
    time = np.minimum(delay, stop)
    event = np.where(delay <= stop, 1, 2)
    assert (time > 0).all() and (time + clock <= 115).all()
    y = labels(d, ix)
    np.testing.assert_array_equal(y, np.where(time <= 20, event, 0))
    dev = d.iloc[ix[ix < len(load_forecasts()[0])]].reset_index(drop=True)
    w = weights(dev)
    truth = np.eye(3)[y[: len(dev)]]
    rows = []
    for split in ("teams", "maps"):
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[ix[a]]) & set(d.series.iloc[ix[b]])
            for key, p in forecast(x, clock, time, event, a, b).items():
                dst = pred.setdefault(key, np.full_like(truth, np.nan))
                assert np.isnan(dst[b]).all()
                dst[b] = p
        np.testing.assert_allclose(pred["direct"], np.load(OUT / f"plantweight-{split}-local.npz")["window"], atol=1e-8)
        for k, p in pred.items():
            np.testing.assert_allclose(p.sum(1), 1)
            if k.endswith(("_end", "_ratio")):
                assert not p[dev.seconds >= 95, 0].any()
        np.savez(OUT / f"planthazard-{split}-local.npz", **pred)
        for target, cols in dict(all=[0, 1, 2], plant=[1], end=[2]).items():
            losses = {k: ((p[:, cols] - truth[:, cols]) ** 2).sum(1) for k, p in pred.items()}
            for key, loss in losses.items():
                for ctrl in ("direct", "direct_end", "clock_end", "hazard_raw"):
                    if key == ctrl:
                        continue
                    rows.append(
                        dict(
                            split=split,
                            target=target,
                            model=key,
                            control=ctrl,
                            brier=w @ loss,
                            **interval(dev, w, losses[ctrl] - loss),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "planthazard.csv", index=False)
    print(out.query("control=='direct' and (target=='all' or split=='maps')").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
