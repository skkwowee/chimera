"""Use severity only as a future training target, never a feature."""

import numpy as np
import pandas as pd
from cleanimpact16 import activity
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, score, weights
from receiver16 import designs
from sklearn.linear_model import Ridge
from social16 import peer_index


def outcomes(n):
    f = np.load(OUT / "hitdepth-labels-local.npz")["first"]
    t, i, j, prev, after, raw, group, armor, tie = f.transpose(2, 0, 1)
    hit = (t > 0) & (t <= 128)
    valid = hit & (tie == 0) & (prev >= after)
    hp = valid * (prev - after) / 100
    head = valid & (group == 1)
    lethal = valid & (after == 0)
    assert (hp >= 0).all() and (hp <= 1).all()
    gun = np.load(OUT / "hurttype-local.npy", mmap_mode="r")[..., 0]
    lag = np.where(gun > 0, gun, 999)
    first = lag.min((1, 2))
    unique = (lag == first[:, None, None]).sum((1, 2)) == 1
    r, b = np.where(valid & (t == first[:, None]) & unique[:, None])
    a = i[r, b]
    dt = lag[r, b, a] - t[r, b]
    assert (dt > 0).all()
    back = np.zeros_like(hit)
    back[r, b] = dt <= 64
    rows = []
    for key, mask in [("scored", r < n), ("extra", r >= n)]:
        for category, flags in dict(
            all=hit, head=head, other=~head, light=hp < 0.3, heavy=hp >= 0.5, armor=armor > 0
        ).items():
            use = mask & flags[r, b]
            survive = use & ~lethal[r, b]
            if not survive.any():
                continue
            rows.append(
                dict(
                    group=key,
                    category=category,
                    events=use.sum(),
                    lethal=lethal[r, b][use].mean(),
                    loss=100 * hp[r, b][use].mean(),
                    survive=survive.sum(),
                    reply=(dt[survive] <= 64).mean(),
                    late=((dt[survive] > 6) & (dt[survive] <= 64)).mean(),
                )
            )
    pd.DataFrame(rows).to_csv(OUT / "depthreturn.csv", index=False)
    return dict(hit=hit, loss=hp, head=head, lethal=lethal, reply=back)


def main():
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    w = weights(dev)
    win = dev.win.to_numpy()
    _, live, v = next(designs(h))
    state = np.dstack([v, activity(h)])
    protected = np.dstack(
        [h[:, -1, :, 6] / 100, h[:, -1, :, 6] > 0, np.load(OUT / "freezebuy-local.npy", mmap_mode="r")[:, 1, :, 4]]
    )
    peer = peer_index(live)
    exposure = v[:, :, [6, 7, 9, 11, 12]]

    def cross(a):
        return (a[:, :, :, None] * exposure[:, :, None, :]).reshape(len(d), 10, -1)

    common = np.dstack([state, protected])
    models = dict(
        base=state,
        armor=common,
        actual=np.dstack([common, cross(protected)]),
        rotated=np.dstack([common, cross(protected[np.arange(len(d))[:, None], peer])]),
    )
    target = outcomes(n)
    y = np.stack(list(target.values()), 2).astype("f")
    assert not y[~live].any()
    placement = []
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"phasepatch-{split}-local.npz")["clock"]
        raw = {}
        for key, z in models.items():
            x = z.astype("f")
            p = np.full((n, 10, len(target)), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                if not len(te):
                    continue
                assert not np.intersect1d(tr, te).size
                fit = Ridge(alpha=50).fit(x[tr][live[tr]], y[tr][live[tr]])
                p[te] = fit.predict(x[te].reshape(-1, x.shape[-1])).reshape(len(te), 10, -1).clip(0, 1)
            assert np.isfinite(p).all()
            p *= live[:n, :, None]
            raw[key] = p
            if key == "base":
                continue
            ctrl = "base" if key == "armor" else "armor"
            for k, label in enumerate(target):
                a = raw[ctrl][:, :, k]
                b = p[:, :, k]
                delta = b - a
                direction = 1 if label == "reply" else -1
                q = (ref + 0.125 * direction * (delta[:, :5].sum(1) - delta[:, 5:].sum(1))).clip(0, 1)
                loss = (q - win) ** 2
                mse = (b - y[:n, :, k]) ** 2
                gain = ((a - y[:n, :, k]) ** 2 - mse).sum(1) / live[:n].sum(1)
                if key == "rotated":
                    delta_actual = raw["actual"][:, :, k] - a
                    actual = (ref + 0.125 * direction * (delta_actual[:, :5].sum(1) - delta_actual[:, 5:].sum(1))).clip(
                        0, 1
                    )
                    effect = loss - (actual - win) ** 2
                    pistol = dev["round"].isin([1, 13]).to_numpy()
                    placement.append(
                        dict(
                            split=split,
                            target=label,
                            pistol=w @ (pistol * effect),
                            other=w @ (~pistol * effect),
                            **interval(dev, w, effect),
                        )
                    )
                rows.append(
                    dict(
                        split=split,
                        model=key,
                        control=ctrl,
                        target=label,
                        mse=w @ (mse.sum(1) / live[:n].sum(1)),
                        player_gain=w @ gain,
                        brier=w @ loss,
                        ece=score(q, win, w)["ece"],
                        **interval(dev, w, (ref - win) ** 2 - loss),
                    )
                )
    pd.DataFrame(placement).to_csv(OUT / "depthplacement.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "depthscore.csv", index=False)


if __name__ == "__main__":
    main()
