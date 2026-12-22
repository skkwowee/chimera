"""Foxglove. Estimate casualties at +32, then forecast the winner.

Fit a small logistic hazard of death by +128 per living actor. Use the
kill, half-second pose, intervening actions and estimated sight. Fit
only on outer training games. Use its forecast on train and held-out
games to predict T win on top of Elderberry Active, with the same
training fold. Compare to direct aggregation of the same actor inputs.
A control rotates individual risk within the remaining team. The team's
expected loss count stays the same. Historical positions with missing
samples contribute zero displacement. Development spectator state only.
"""

import numpy as np
import pandas as pd
from dahliagrid16 import grid
from dahliavalue16 import OUT, design, design_inputs, development, first, fit, folds, ground, intercept, read
from elderberrybank16 import BANK
from elderberryupdate16 import features
from gapfresh16 import rotate
from rotateroute16 import bootstrap
from salalbank16 import geometry
from scipy.special import expit


def personal(z):
    x = grid(z)
    now = x[:, 7]
    live = now[:, :, 5] > 0
    g = geometry(z["frame"], now[:, None], np.arange(len(x)), z["seconds"][:, None] + 0.5)[:, 0]
    pos = np.arange(10)
    enemy = (pos[:, None] // 5 != pos // 5) & live[:, :, None] & live[:, None, :]
    hero = pos == z["i"][:, None]
    hp = now[:, :, 5] / 100
    stock = now[:, :, 7] / 5000
    with np.load(BANK) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        death = f["death"] <= 128
        shot = f["shot"] <= 32
        hurt = f["injury"] <= 32

    def velocity(j):
        return np.linalg.norm(x[:, j, :, :2] - x[:, j - 1, :, :2], axis=-1) * 8 * (x[:, j - 1, :, 5] > 0)

    pace = velocity(7)
    brake = (velocity(3) >= 120) & (pace < 70)
    slow = pace < 70
    line = (g[:, :, :, 3] * enemy).astype(bool)
    openline = line.any(2)
    under = line.any(1)
    direct = (g[:, :, :, 6] * enemy).max(2)
    fine = (g[:, :, :, 5] * line).max(1)
    incoming = (g[:, :, :, 6] * enemy).max(1)
    one = (g[:, :, :, 0] * enemy).max(1)
    same = ~(pos[:, None] // 5 != pos // 5) & (pos[:, None] != pos)
    help = (g[:, :, :, 0] * same).max(1)
    old = z["geom"][:, 1, :, :, 3] * enemy
    new = under & ~old.any(1)
    cover = (line.transpose(0, 2, 1) & (line.sum(1) > 1)[:, None, :]).any(2)
    sel = (
        hp,
        stock,
        hero,
        now[:, :, 9],
        now[:, :, 12],
        now[:, :, 14] > 0,
        now[:, :, 8] == 0,
        shot,
        hurt,
        slow,
        brake,
        openline,
        under,
        one,
        help,
        direct,
        fine,
        incoming,
        new,
        cover,
        line.sum(1) > 1,
        under & slow,
        under & brake,
        incoming * hp,
        under & shot,
        under & ~openline,
        one * (1 - help),
        hurt * incoming,
        one * shot,
    )
    return live, np.stack(sel, axis=2).astype(float), death.astype(float), hp, hero, stock


def risk_terms(live, risk, hp, hero, stock):
    sign = np.r_[np.ones(5), -np.ones(5)]
    risk = risk * live
    rivals = live.reshape(-1, 2, 5).sum(2).repeat(5, axis=1)
    return np.stack([v @ sign for v in (risk, risk * hp, risk * stock, risk * hero, risk * (rivals == 1), risk**2)], 1)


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
    live, signals, target, hp, hero, stock = personal(z)
    ft = dict(active=features(z)["active"])
    ft["direct"] = np.c_[ft["active"], np.einsum("bij,bi,i->bj", signals, live, np.r_[np.ones(5), -np.ones(5)])]
    tr_index = np.arange(len(r))[:, None]
    cycle = rotate(live)
    pick = np.where(live & keep[:, None])
    event = signals[pick]
    label = target[pick]
    cnt = live[b].sum(1).clip(1)
    assert cycle.shape == live.shape
    rows = []
    for s in ("strict", "teams", "maps"):
        pred = {k: np.full(len(r), np.nan) for k in ("kill", "active", "direct", "hazard", "peer", "combined")}
        pit = np.zeros(live.shape)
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
            selected = a[pick[0]]
            # Fixed physical scales for the pooled mortality fit.
            beta = fit(intercept(event[selected]), label[selected], 35)
            p = np.zeros(live.shape)
            p[pick] = expit(intercept(event) @ beta)
            pit[c] = p[c]
            risk = risk_terms(live, p, hp, hero, stock)
            moved = p[tr_index, cycle] * live
            np.testing.assert_allclose(moved.reshape(-1, 2, 5).sum(2), p.reshape(-1, 2, 5).sum(2))
            ft["hazard"] = np.c_[ft["active"], risk]
            ft["peer"] = np.c_[ft["active"], risk_terms(live, moved, hp, hero, stock)]
            ft["combined"] = np.c_[ft["direct"], risk]
            for key in ("active", "direct", "hazard", "combined"):
                m = ft[key]
                mu = m[a].mean(0)
                sd = m[a].std(0).clip(0.05)
                inp = intercept(((m[a] - mu) / sd).clip(-5, 5))
                coeff = fit(inp, y[r[a]], 350, offset[a] * z["sign"][a])
                for name in [key, "peer"] if key == "hazard" else [key]:
                    step = intercept(((ft[name][c] - mu) / sd).clip(-5, 5)) @ coeff
                    pred[name][c] = expit(offset[c] * z["sign"][c] + step)
        with np.load(OUT / f"dahliavalue-{s}-local.npz") as f:
            np.testing.assert_allclose(pred["kill"][b], f["access"][b], atol=1e-7)
        with np.load(OUT / f"elderberryupdate-{s}-local.npz") as f:
            np.testing.assert_allclose(pred["active"][b], f["active"][b], atol=1e-7)
        np.savez(OUT / f"foxgloveprice-{s}-local.npz", kills=z["kills"], keep=keep, death=pit, **pred)
        # Weight clocks equally in the individual mortality audit.
        for tag, q in (
            ("peer", pit[tr_index, cycle]),
            ("uniform", np.repeat((pit.reshape(-1, 2, 5).sum(2) / live.reshape(-1, 2, 5).sum(2).clip(1)), 5, axis=1)),
        ):
            base = (((q[b] - target[b]) ** 2) * live[b]).sum(1) / cnt
            loss = (((pit[b] - target[b]) ** 2) * live[b]).sum(1) / cnt
            rows.append(
                dict(
                    split=s,
                    scope="death",
                    model="hazard",
                    ref=tag,
                    n=len(b),
                    base=base.mean(),
                    score=loss.mean(),
                    **bootstrap(d, r[b])(base - loss),
                )
            )
        for name, k in scopes.items():
            stat = bootstrap(d, r[k])
            for before, after in [
                ("active", "hazard"),
                ("peer", "hazard"),
                ("direct", "hazard"),
                ("active", "direct"),
                ("direct", "combined"),
                ("kill", "hazard"),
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
    pd.DataFrame(rows).to_csv(OUT / "foxgloveprice.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
