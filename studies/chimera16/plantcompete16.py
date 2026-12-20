"""Competing next events and nested round prediction. Spectator development only."""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from eventowner16 import designs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from plantbridge16 import predict
from plantcall16 import features
from plantvision16 import cues


def labels(d, ix):
    end = round_limits(d)
    np.testing.assert_array_equal(end, pd.read_csv(OUT.parent / "chimera12/endpoint/labels.csv").remaining)
    plant = np.load(OUT / "plantregion-local.npz")["delay"][ix] * 64
    stop = end[ix]
    assert (plant[np.isfinite(plant)] <= stop[np.isfinite(plant)]).all()
    return np.select([plant <= 1280, stop <= 1280], [1, 2], default=0)


def main():
    d, h, _, _ = development()
    ix, _, xs = features(d, h)
    n = len(load_forecasts()[0])
    mask = ix < n
    dev = d.iloc[ix[mask]].reset_index(drop=True)
    w = weights(dev)
    y = labels(d, ix)
    print(np.bincount(y[mask]), flush=True)
    win = d.win.to_numpy()[ix]
    vision = cues(d, h, ix)
    raw = xs["full"]
    base = designs(d, h)[0]["step"][ix]
    variants = {"route": raw, **{k: np.c_[raw, v] for k, v in vision.items()}}
    rows = []
    for split in ("teams", "maps"):
        pred = {}
        for _, _, tr, te in folds(d, split == "maps"):
            a = np.flatnonzero(np.isin(ix, tr))
            b = np.flatnonzero(np.isin(ix, te))
            if not len(b):
                continue
            assert not set(d.series.iloc[ix[a]]) & set(d.series.iloc[ix[b]])
            g = pd.factorize(d.series.iloc[ix[a]], sort=True)[0] % 3

            def record(key, value, pred=pred, b=b):
                arr = pred.setdefault(key, np.full((len(dev), value.shape[1]), np.nan))
                assert np.isnan(arr[b]).all()
                arr[b] = value

            for name, x in variants.items():
                record(name, predict(x, y, a, b))
            x = variants["actual"]
            prob = np.zeros((len(ix), 3))
            single = np.zeros(len(ix))
            for train, test in [(a[g != k], a[g == k]) for k in range(3)] + [(a, b)]:
                prob[test] = predict(x, y, train, test)
                single[test] = predict(x, y == 1, train, test)[:, 1]
            record("binary", single[b, None])
            np.testing.assert_allclose(prob[b], pred["actual"][b])
            direct = np.c_[base, x]
            for key, z in dict(
                base=base,
                direct=direct,
                plant=np.c_[direct, single],
                compete=np.c_[direct, prob[:, 1:]],
                compact=np.c_[base, prob[:, 1:]],
            ).items():
                record("win_" + key, predict(z, win, a, b)[:, 1:])
        assert all(np.isfinite(v).all() for v in pred.values())
        np.savez(OUT / f"plantcompete-{split}-local.npz", **pred)
        for target, j in [("plant", 1), ("end", 2), ("win", -1)]:
            truth = win[mask] if j == -1 else y[mask] == j
            if j == -1:
                pairs = [
                    ("win_direct", "win_base"),
                    ("win_compact", "win_base"),
                    ("win_compete", "win_base"),
                    ("win_compete", "win_direct"),
                    ("win_compete", "win_plant"),
                ]
            else:
                pairs = [
                    ("team", "route"),
                    ("actual", "route"),
                    ("carrier", "team"),
                    ("escort", "team"),
                    ("actual", "team"),
                    ("actual", "wrong"),
                ]
                if j == 1:
                    pairs.append(("actual", "binary"))
            for model, control in pairs:
                p, q = [pred[k][:, j if pred[k].shape[1] > 1 else 0] for k in (model, control)]
                loss = (p - truth) ** 2
                rows.append(
                    dict(
                        split=split,
                        target=target,
                        model=model,
                        control=control,
                        n=len(p),
                        events=truth.sum(),
                        rate=w @ truth,
                        mean=w @ p,
                        brier=w @ loss,
                        **interval(dev, w, (q - truth) ** 2 - loss),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantcompete.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
