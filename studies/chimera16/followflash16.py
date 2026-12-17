"""Who first damages an opponent within two seconds after recent flash exposure?"""

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, folds, load_forecasts
from scipy.optimize import minimize
from scipy.special import log_softmax

# isort: split
from firstweight15 import interval
from swing15 import weights


def design(h, age):
    opposite = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    links = (age >= 0) & opposite
    i, b = np.where(links.sum(1) == 1)
    a = links[i, :, b].argmax(1)
    live = h[:, -1, :, 5] > 0
    keep = live[i, a] & live[i, b] & ((live[i] & opposite[b]).sum(1) >= 2)
    i, a, b = i[keep], a[keep], b[keep]
    x = h[i, -1]
    pos = x[:, :, :3]
    mask = live[i] & opposite[b]
    who = np.arange(10)[None, :]
    j = np.arange(len(i))
    v = pos[j, b, None] - pos
    dist = np.linalg.norm(v, axis=2)
    yaw, pitch = np.deg2rad(x[..., 3:5]).transpose(2, 0, 1)
    aim = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], 2)
    cosine = (aim * v).sum(2) / dist.clip(min=1)
    move = pos - h[i, -3, :, :3]
    closing = (move * v).sum(2) / dist.clip(min=1) / 200
    flash = np.load(DEST / "observed_local.npy", mmap_mode="r")[i, -1, :, 1]
    recent = np.load(DEST / "contact_local.npy", mmap_mode="r")[i, -4:].sum(1) > 0
    common = np.stack(
        np.broadcast_arrays(
            np.ones_like(dist),
            np.log1p(dist / 300),
            cosine,
            cosine > 0.95,
            cosine > 0.995,
            closing,
            x[..., 5] / 100,
            flash > 0,
            flash[j, b, None] > 0,
            age[i, a, b, None] / 128,
            recent[j, :, b],
            recent[j, b, :],
            b[:, None] < 5,
        ),
        2,
    )
    match = abs(dist - dist[j, a, None]) / 600 + abs(cosine - cosine[j, a, None])
    alt = np.where(mask & (who != a[:, None]), match, np.inf).argmin(1)
    assert (alt != a).all() and mask[j, alt].all()

    def extra(k):
        gap = pos[j, k, None] - pos
        return np.stack(
            [who == k[:, None], np.linalg.norm(gap, axis=2) / 1500, (move * move[j, k, None]).sum(2) / 40000], 2
        )

    return (
        i,
        b,
        mask,
        dict(context=common, actual=np.dstack([common, extra(a)]), matched=np.dstack([common, extra(alt)])),
    )


def predict(x, mask, y, tr, te):
    def logs(beta, ix):
        return log_softmax(np.column_stack([np.where(mask[ix], x[ix] @ beta, -np.inf), np.zeros(len(ix))]), axis=1)

    def objective(beta):
        lp = logs(beta, tr)
        loss = -(y[tr] * np.maximum(lp, -1e4)).sum() + 2 * (beta @ beta)
        grad = np.einsum("ij,ijk->k", (np.exp(lp) - y[tr])[:, :10], x[tr]) + 4 * beta
        return loss, grad

    model = minimize(objective, np.zeros(x.shape[2]), jac=True, method="L-BFGS-B")
    assert model.success
    return np.exp(logs(model.x, te))


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    cache = np.load(OUT / "flashlinks-local.npz")
    i, b, mask, features = design(h, cache["age"])
    damage = np.load(OUT / "outcomes-local.npz")["damage"][i, :, b]
    t = np.where((damage > 0) & (damage <= 128) & mask, damage, 129)
    cand = np.column_stack([t, np.full(len(i), 129)])
    y = cand == cand.min(1)[:, None]
    y[:, :10] &= t <= 128
    y = y / y.sum(1, keepdims=True)
    sub = np.flatnonzero(i < len(dev))
    frame = dev.iloc[i[sub]].reset_index(drop=True)
    print(len(sub), frame.series.nunique(), y[sub, -1].sum(), cache["proxy"][i[sub]].sum())
    w = weights(frame)
    rows = []
    for split in ("teams", "maps"):
        p = {k: np.full_like(y, np.nan) for k in features}
        for _, _, train, test in folds(d, split == "maps"):
            tr = np.flatnonzero(np.isin(i, train))
            te = np.flatnonzero(np.isin(i, test))
            if not len(te):
                continue
            for k, x in features.items():
                p[k][te] = predict(x, mask, y, tr, te)
        for k in p:
            np.testing.assert_allclose(p[k][sub].sum(1), 1)
            loss = ((p[k][sub] - y[sub]) ** 2).sum(1)
            actual = ((p["actual"][sub] - y[sub]) ** 2).sum(1)
            rows.append(
                dict(
                    split=split,
                    model=k,
                    exposures=len(sub),
                    windows=len(np.unique(i[sub])),
                    proxy=int(cache["proxy"][i[sub]].sum()),
                    events=int((1 - y[sub, -1]).sum()),
                    observed=w @ (1 - y[sub, -1]),
                    predicted=w @ (1 - p[k][sub, -1]),
                    brier=w @ loss,
                    **interval(frame, w, loss - actual),
                )
            )
    out = pd.DataFrame(rows)
    print(out.round(6).to_string(index=False))
    out.to_csv(OUT / "followflash.csv", index=False)


if __name__ == "__main__":
    main()
