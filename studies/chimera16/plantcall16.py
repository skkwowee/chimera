"""Score spectator calls for a plant at the nearer or farther historical region.
Regions ordered at each forecast by the current carrier's route distance.
No future site information determines eligibility or the first alert.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from sklearn.linear_model import LogisticRegression


def features(d, h):
    data = np.load(OUT / "forkpath-local.npz")
    ix = np.flatnonzero(data["source"] > 0)
    assert (data["source"][ix] < d["round"].to_numpy()[ix]).all()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0]
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[ix, -1]
    c = inv.argmax(1)
    r = np.arange(len(ix))
    x = h[ix, -1]
    live = x[:, :, 5] > 0
    assert (inv.sum(1) == 1).all() and live[r, c].all() and not x[:, 0, 13].any()
    paths = data["dist"][ix, ..., 0]
    order = paths[r, :, -1, c].argsort(1)
    dist = paths[r[:, None], order]
    near = dist[:, :, -1]
    prox = np.exp(-near / 700) * live[:, None, :]
    advance = np.clip((dist[:, :, 0] - near) / 500, -1, 1) * live[:, None, :]
    clock = d.seconds.to_numpy()[ix] / 100
    carrier = np.c_[
        clock, clock**2, x[r, c, 5] / 100, zone[r, c], near[r, :, c] / 2000, prox[r, :, c], advance[r, :, c]
    ]
    state = np.c_[carrier, live.reshape(len(ix), 2, 5).sum(2), x[:, :, 5].reshape(len(ix), 2, 5).sum(2) / 500]
    others = live.copy()
    others[r, c] = False

    def group(s):
        q = prox[:, :, s] * others[:, None, s]
        v = advance[:, :, s] * others[:, None, s]
        return np.stack([q.sum(2), q.max(2), v.sum(2), (v * q).sum(2)], axis=2)

    attack = group(slice(0, 5))
    defence = group(slice(5, 10))

    def flat(a):
        return a.reshape(len(a), -1)

    team = np.c_[state, flat(attack)]

    def add(ct):
        return np.c_[
            team, flat(ct), attack[:, :, 0] * ct[:, :, 0], prox[r, :, c] * ct[:, :, 0], advance[r, :, c] * ct[:, :, 2]
        ]

    unordered = defence[r[:, None], defence[:, :, 0].argsort(1)]
    return (
        ix,
        order,
        dict(
            unordered=add(unordered),
            carrier=carrier,
            state=state,
            team=team,
            full=add(defence),
            mirror=add(defence[:, ::-1]),
        ),
    )


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    ix, order, xs = features(d, h)
    data = np.load(OUT / "plantregion-local.npz")
    delay = data["delay"][ix]
    region = data["region"][ix]
    trusted = data["trusted"][ix].astype(bool)
    event = (delay > 0) & (delay <= 20)
    assert np.isin(region[event], [0, 1]).all()
    y = np.where(event, 1 + (region != order[:, 0]).astype(int), 0)
    scored = ix < n
    assert scored.sum() == 5831 and event[scored].sum() == 919
    dev = d.iloc[ix[scored]].reset_index(drop=True)
    keys = ["series", "demo", "round"]
    rounds = dev.drop_duplicates(keys).shape[0]
    planted = dev[event[scored]].drop_duplicates(keys).shape[0]
    w = weights(dev)
    rows = []
    calls = []
    for split in ("teams", "maps"):
        pred = {}
        for name, x in xs.items():
            p = pred[name] = np.full((scored.sum(), 3), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(ix, tr)
                test = np.flatnonzero(np.isin(ix, te))
                if not len(test):
                    continue
                assert np.isnan(p[test]).all() and not train[test].any()
                fit = LogisticRegression(C=0.1, max_iter=400).fit(x[train], y[train])
                assert fit.n_iter_.max() < 400
                p[test] = fit.predict_proba(x[test])
            np.testing.assert_allclose(p.sum(1), 1)
        np.savez(OUT / f"plantcall-{split}-local.npz", ix=ix[scored], order=order[scored], **pred)
        losses = {k: ((p - np.eye(3)[y[scored]]) ** 2).sum(1) for k, p in pred.items()}
        for name, p in pred.items():
            for ref in ("carrier", "state", "team", "mirror", "unordered"):
                if name == ref:
                    continue
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        reference=ref,
                        brier=w @ losses[name],
                        binary=w @ ((p[:, 0] - ~event[scored]) ** 2),
                        **interval(dev, w, losses[ref] - losses[name]),
                    )
                )
            guess = p[:, 1:].argmax(1) + 1
            in_zone = xs["carrier"][: len(dev), 3] > 0
            confidence = p[:, 1:].max(1)
            for threshold in (0.4, 0.5, 0.6, 0.7, 0.8):
                loc = dev[confidence >= threshold].sort_values("seconds").drop_duplicates(keys).index.to_numpy()
                if not len(loc):
                    continue
                hit = guess[loc] == y[loc]
                lead = delay[loc][hit]
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=threshold,
                        eligible=rounds,
                        plant_rounds=planted,
                        calls=len(loc),
                        hits=hit.sum(),
                        trusted_hits=(hit & trusted[loc]).sum(),
                        always_near=(y[loc] == 1).sum(),
                        outside=(~in_zone[loc]).sum(),
                        outside_hits=(hit & ~in_zone[loc]).sum(),
                        outside_early=(hit & ~in_zone[loc] & (delay[loc] >= 5)).sum(),
                        wrong_region=(~hit & event[loc]).sum(),
                        no_plant=(~event[loc]).sum(),
                        far_calls=(guess[loc] == 2).sum(),
                        far_hits=((guess[loc] == 2) & hit).sum(),
                        precision=hit.mean(),
                        forecast=confidence[loc].mean(),
                        lead=np.median(lead) if len(lead) else np.nan,
                        lead5=(lead >= 5).sum(),
                        lead10=(lead >= 10).sum(),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "plantcall.csv", index=False)
    alerts = pd.DataFrame(calls)
    alerts.to_csv(OUT / "plantcalls.csv", index=False)
    print(out[out.model == "full"].round(5).to_string(index=False))
    print(alerts[(alerts.model == "full") | (alerts.threshold == 0.6)].round(4).to_string(index=False))


if __name__ == "__main__":
    main()
