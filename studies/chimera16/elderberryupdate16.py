"""Elderberry. What does a half second of action add to round pricing?

Stay on the same active kill clocks still open at tick +32, including
players who fell. Use Dahlia Access at the original kill. Fit a ridge
correction to its training-fold logits using updated resources, positions
and sight. Measure the incremental contribution of posture, conditional
on current resources and sight. For the wrong-player control rotate
movement and turn within each living team at inference. No realized
future posture or held probability enters a fit. Spectator review only.
"""

import numpy as np
import pandas as pd
from dahliagrid16 import grid
from dahliavalue16 import OUT, design, design_inputs, development, first, fit, folds, ground, intercept, read
from elderberrybank16 import motion
from gapfresh16 import rotate
from rotateroute16 import bootstrap
from salalbank16 import geometry
from scipy.special import expit


def features(z):
    row = np.arange(len(z["r"]))[:, None]
    x = grid(z)
    start = x[:, 3]
    end = x[:, 7]
    old = z["geom"][:, 1]
    g = geometry(z["frame"], end[:, None], np.arange(len(x)), z["seconds"][:, None] + 0.5)[:, 0]
    live = end[:, :, 5] > 0
    assert not (live & ~(start[:, :, 5] > 0)).any()
    sign = np.r_[np.ones(5), -np.ones(5)]
    pos = np.arange(10)
    enemy = (pos[:, None] // 5 != pos // 5) & live[:, :, None] & live[:, None, :]
    hero = pos == z["i"][:, None]
    hp = end[:, :, 5] / 100
    gun = end[:, :, 7] / 5000

    def pool(*vals):
        return np.stack([(v * live) @ sign for v in vals], axis=1)

    inventory = pool(live, hp, gun, hero, hero * hp, end[:, :, 9], end[:, :, 12], end[:, :, 14] > 0)
    base = np.c_[inventory, end[:, :, 13].max(1), live[:, :5].sum(1) == 0, live[:, 5:].sum(1) == 0]
    yaw, disp = motion(start, end)

    def angle(block, j):
        line = block[:, :, :, 3] * enemy
        openline = line.any(2)
        under = line.any(1)
        tight = (block[:, :, :, 6] * enemy).max(2)
        risk = (block[:, :, :, 6] * enemy).max(1)
        geom = pool(
            openline,
            under,
            tight,
            risk,
            openline * hp,
            under * hp,
            tight * gun,
            under * hero,
            (line.sum(2) > 1),
            line.sum(1) > 1,
            openline & ~under,
            under & ~openline,
        )
        turn = yaw[row, j] != 0
        move = disp[row, j]
        new = turn & openline
        return geom, pool(
            turn,
            move == 0,
            move == 1,
            move == 2,
            move > 2,
            new,
            turn & under,
            new * tight,
            turn * hero,
            new * hp,
            (move == 1) & under,
            (move == 2) & under,
            turn & ~under,
        )

    static, _ = angle(old, pos)
    current, act = angle(g, pos)
    _, swapped = angle(g, rotate(live))
    return dict(
        stock=base,
        old=np.c_[base, static],
        fresh=np.c_[base, current],
        active=np.c_[base, current, act],
        peer=np.c_[base, current, swapped],
    )


def main():
    z = read()
    ground(z)
    d, h = development()[:2]
    z["open"] = z["remaining"] > 0
    raw = design_inputs(z, d, h)
    r = z["r"]
    y = d.win.to_numpy(float)
    won = np.where(z["sign"] > 0, y[r], 1 - y[r])
    keep = z["active"] & (z["remaining"] > 32)
    b = np.where(keep)[0]
    scopes = dict(all=b, first=b[first(r[b], z["tick"][b], -b)], plant=b[z["plant"][b]], pre=b[~z["plant"][b]])
    ft = features(z)
    rows = []
    for s in ("strict", "teams", "maps"):
        pred = {k: np.full(len(r), np.nan) for k in ("kill", *ft)}
        train, test = folds(d, np.arange(len(d)), s)
        for tr, te in zip(train, test, strict=True):
            u = tr[r] & z["open"]
            a, c = tr[r] & keep, te[r] & keep
            if not c.any():
                continue
            mu = z["regular"][tr].mean(0)
            sd = z["regular"][tr].std(0).clip(0.05)
            xx = intercept(((z["regular"][tr] - mu) / sd).clip(-5, 5))
            prior = (intercept(((z["exact"] - mu) / sd).clip(-5, 5)) @ fit(xx, y[tr], 100)) * z["sign"]
            x = intercept(design(raw["access"], u))
            offset = prior + x @ fit(x[u], won[u], 300, prior[u])
            pred["kill"][c] = expit(offset[c] * z["sign"][c])
            for key in ("stock", "old", "fresh", "active"):
                m = ft[key]
                mu = m[a].mean(0)
                sd = m[a].std(0).clip(0.05)
                inp = intercept(((m[a] - mu) / sd).clip(-5, 5))
                coeff = fit(inp, y[r[a]], 350, offset[a] * z["sign"][a])
                for name in [key, "peer"] if key == "active" else [key]:
                    step = intercept(((ft[name][c] - mu) / sd).clip(-5, 5)) @ coeff
                    pred[name][c] = expit(offset[c] * z["sign"][c] + step)
        with np.load(OUT / f"dahliavalue-{s}-local.npz") as f:
            np.testing.assert_allclose(pred["kill"][b], f["access"][b], atol=1e-7)
        np.savez(OUT / f"elderberryupdate-{s}-local.npz", kills=z["kills"], keep=keep, **pred)
        for name, k in scopes.items():
            stat = bootstrap(d, r[k])
            for before, after in [
                ("kill", "stock"),
                ("stock", "fresh"),
                ("old", "fresh"),
                ("fresh", "active"),
                ("peer", "active"),
                ("kill", "active"),
            ]:
                base = (pred[before][k] - y[r[k]]) ** 2
                loss = (pred[after][k] - y[r[k]]) ** 2
                rows.append(
                    dict(
                        split=s,
                        scope=name,
                        model=after,
                        ref=before,
                        n=len(k),
                        base=base.mean(),
                        score=loss.mean(),
                        **stat(base - loss),
                    )
                )
                if name == "all":
                    print(s, before, after, base.mean(), loss.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)
    pd.DataFrame(rows).to_csv(OUT / "elderberryupdate.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
