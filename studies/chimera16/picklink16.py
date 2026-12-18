"""Predict damage and winners after a primary objective or utility pickup."""

import numpy as np
import pandas as pd
import torch
from firstrike16 import I, J, fit, labels
from history16 import OUT, development, folds, load_forecasts
from order16 import context, interval, score, weights
from projecthit16 import recipes
from sklearn.linear_model import LogisticRegression
from social16 import peer_index


def links(h):
    z = pd.read_pickle(OUT / "pickcue-local.pkl")
    live = h[:, -1, :, 5] > 0
    # Use the most recent eligible event per living source with a full post-event bin.
    z = z.dropna(subset=["speed"])
    z = z[(z.lag > 32) & live[z.row, z.slot]].sort_values("lag").drop_duplicates(["row", "slot"]).reset_index(drop=True)
    assert z[["x", "y", "z", "speed", "radius"]].notna().all().all()
    a, i = np.where(live[z.row] & ((np.arange(10) // 5) != z.slot.to_numpy()[:, None] // 5))
    r = z.row.to_numpy()[a]
    j = z.slot.to_numpy()[a]
    g = 8 - (z.lag.to_numpy()[a] - 1) // 32
    assert ((g >= 1) & (g <= 7)).all()
    # g indexes the half-second grid following the pickup in the 17-frame array, with offset 8.
    g += 8
    assert ((16 - g) * 32 < z.lag.to_numpy()[a]).all() and ((17 - g) * 32 >= z.lag.to_numpy()[a]).all()
    origin = z[["x", "y", "z"]].to_numpy()[a]
    source = origin - h[r, g - 1, i, :3]
    theta = np.rad2deg(np.arctan2(source[:, 1], source[:, 0]))
    distance = np.linalg.norm(source, axis=1)
    radius = z.radius.to_numpy()[a]
    inside = (radius > 0) & (distance <= radius)
    view = np.load(OUT / "pastview-local.npz")["possible"]
    hidden = ~(view[r, g - 9, i, j] | view[r, g - 8, i, j])
    close = np.exp(-distance / 700)
    bomb = z.bomb.to_numpy()[a]

    def err(t):
        return np.abs((theta - h[r, t, i, 3] + 180) % 360 - 180)

    def motion(t):
        return ((h[r, t + 1, i, :3] - h[r, t, i, :3]) * source).sum(1) / distance.clip(min=1) / 125

    def response(t):
        turn = (err(t) - err(t + 1)) / 90
        approach = motion(t)
        return np.column_stack(
            [
                turn * close,
                turn * inside,
                turn * inside * hidden,
                turn * inside * bomb,
                approach * close,
                approach * inside,
            ]
        )

    prior = response(g - 2)
    post = response(g)
    peer = peer_index(live)[r, i]

    def scatter(values, who):
        out = np.zeros((len(h), 50, values.shape[1]), dtype="f")
        out[r, who * 5 + j % 5] = values
        return out

    shared = np.column_stack(
        [
            np.ones(len(r)),
            bomb,
            z.bundle.to_numpy()[a],
            z.lag.to_numpy()[a] / 256,
            z.speed.to_numpy()[a] / 250,
            z.death.to_numpy()[a],
            z.killed.to_numpy()[a],
            z.dropdeath.to_numpy()[a],
            close,
            hidden,
            err(g - 1) / 180,
        ]
    )
    sound = np.column_stack([radius > 0, inside, inside * hidden, inside * bomb])
    fast = z.speed.to_numpy()[a] >= 140
    proxy = fast & (distance <= 1100)
    speed = scatter(np.column_stack([fast, proxy, proxy * hidden, proxy * bomb]), i)
    base = scatter(shared, i)
    cues = scatter(sound, i)
    return z, dict(
        base=base,
        speed=np.dstack([base, speed]),
        sound=np.dstack([base, cues]),
        actual=np.dstack([base, cues, scatter(post, i)]),
        peer=np.dstack([base, cues, scatter(post, peer)]),
        prior=np.dstack([base, cues, scatter(prior, i)]),
    )


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    n = len(dev)
    z, models = links(h)
    ix = np.unique(z.row)
    test = ix[ix < n]
    print(len(ix), len(test), flush=True)
    valid, data = recipes(h)
    y = labels(valid, 192)
    shared = data["speed"][ix]
    del data
    state = context(d, h)[0][ix]
    val = d.win.to_numpy()[ix]
    mask = torch.as_tensor(valid[ix], device="cuda")
    target = torch.as_tensor(y[ix], device="cuda")
    rows = []
    for split in ("teams", "maps"):
        route = np.load(OUT / f"forkmix-{split}-local.npz")["both"]
        damage = {}
        winner = {}
        for key, v in models.items():
            extra = v[ix]
            # Bind pool weights to the receiver's own cutoff pose, health and equipment.
            strength = (h[ix, -1][:, I, 5] / 100 + h[ix, -1][:, I, 7] / 5000) / 2
            proximity = np.exp(-np.linalg.norm(h[ix, -1][:, I, :3] - h[ix, -1][:, J, :3], axis=2) / 700)
            pool = np.dstack([extra, extra * (strength * proximity)[..., None]])
            features = np.c_[state, pool.reshape(len(ix), 2, 25, -1).sum(2).reshape(len(ix), -1) / 5]
            x = torch.as_tensor(np.dstack([shared, extra]), device="cuda", dtype=torch.float32)
            p = np.full((len(test), 51), np.nan)
            raw = np.full(len(test), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                a = np.flatnonzero(np.isin(ix, tr))
                b = np.flatnonzero(np.isin(ix, te))
                if not len(b):
                    continue
                p[b] = fit(x, mask, target, a, b)
                raw[b] = (
                    LogisticRegression(C=0.1, max_iter=400).fit(features[a], val[a]).predict_proba(features[b])[:, 1]
                )
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            damage[key] = p
            winner[key] = raw
            print(split, key, flush=True)
        f = dev.iloc[test]
        w = weights(f)
        for k in ("base", "speed", "sound", "prior", "peer"):
            candidate = "sound" if k in ("base", "speed") else "actual"
            for task in ("first_damage", "picker_hit", "win"):
                if task == "win":
                    u = route
                    v = u.copy()
                    v[test] = (u[test] + 0.5 * (winner[candidate] - winner[k])).clip(0, 1)
                    truth = dev.win.to_numpy()
                    frame = dev
                    weight = weights(dev)
                else:
                    u, v, truth = damage[k], damage[candidate], y[test]
                    if task == "picker_hit":
                        flag = models["base"][test, :, 0]
                        u, v, truth = [(a[:, :50] * flag).sum(1) for a in (u, v, truth)]
                    frame = f
                    weight = w
                e0 = (u - truth) ** 2
                e1 = (v - truth) ** 2
                if e0.ndim == 2:
                    e0, e1 = e0.sum(1), e1.sum(1)
                rows.append(
                    dict(
                        split=split,
                        task=task,
                        model=candidate,
                        control=k,
                        n=len(frame),
                        baseline=weight @ e0,
                        brier=weight @ e1,
                        ece=score(v, truth, weight)["ece"] if task == "win" else None,
                        **interval(frame, weight, e0 - e1),
                    )
                )
        pd.DataFrame(rows).to_csv(OUT / "picklink.csv", index=False)


if __name__ == "__main__":
    main()
