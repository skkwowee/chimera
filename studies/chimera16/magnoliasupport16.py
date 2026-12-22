"""Magnolia. Who else fires when another teammate trades?

Credit belongs to the unique gun killer. Measure all other live
opponents of the original killer at the pause, scoring every clock
with two or more candidates. Backup requires firearm discharge
within the window up to and including a teammate's return, regardless
of aim. Everyone is negative if there is no trade. Include the future
credited shooter as a negative for the backup task. All labels are
for evaluation only.

In this development pool, every uniquely credited gun kill includes
gunfire and damage by that shooter. Recover role forecasts from Bound
and Direct by subtracting the credit probability from hit and fire
and subtracting the safe trade probability from survival. Clip at
zero and cap at the probability of a teammate's return. Raw omits
the upper clipping. Cover predicts the backup paths explicitly.
Equal gives every live player the same conditional propensity given
a teammate's return. Keep predicted team totals. Rotate reassigns
that propensity across living teammates while retaining each
individual's chance of a teammate getting credit.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from magnoliacover16 import TEST, path
from magnoliascore16 import OUT, SPLITS, bootstrap, development, load, panels, read, rotate, targets

TASKS = ("survive", "hit", "fire", "fell")
USE = [0, 1, 3, 4]


def pool(z, i, truth):
    b = np.arange(len(i))
    hero = z["i"][i]
    slots = (1 - hero // 5)[:, None] * 5 + np.arange(5)
    live = z["live"][i]
    valid = live[b[:, None], slots]
    tag = truth[0][i, hero]
    chosen = (tag[:, None] < 10) & (np.arange(5) == tag[:, None] % 5)
    ev = truth[2][i, hero][:, :, USE]
    assert ev[chosen][:, [1, 2]].all()
    assert not ev[chosen][:, 3].any()
    active = (tag[:, None] < 10) & valid & ~chosen
    y = ev * active[:, :, None]
    assert not (y > ev).any()
    return hero, slots, valid, y


def chance(p, h, valid):
    b = np.arange(len(h))
    src = p["cause"][b, h].reshape(-1, 2, 5).sum(1)
    other = (src.sum(1, keepdims=True) - src).clip(0) * valid
    return src, other


def subtraction(p, h, valid):
    b = np.arange(len(h))
    src, other = chance(p, h, valid)
    both = p["safe"][b, h].reshape(-1, 2, 5).sum(1)
    lower = np.stack([both, src, src, np.zeros_like(src)], 2)
    raw = (p["events"][b, h][:, :, USE] - lower).clip(0) * valid[:, :, None]
    return raw, np.minimum(raw, other[:, :, None])


def main():
    z, v = load()
    d = development()[0]
    truth = targets(z)
    rows = []
    for s in SPLITS:
        i, p = read(z, s, "bound")
        j, a = read(z, s, "direct")
        np.testing.assert_array_equal(i, j)
        h, slots, valid, y = pool(z, i, truth)
        n = valid.sum(1)
        forecasts = {}
        forecasts["raw"], forecasts["bound"] = subtraction(p, h, valid)
        _, forecasts["direct"] = subtraction(a, h, valid)
        for key in ("cover",) + (TEST if s == "strict" else ()):
            j, q = read(z, s, key, path)
            np.testing.assert_array_equal(i, j)
            _, cap = chance(q, h, valid)
            event = q["events"][np.arange(len(i)), h][:, :, USE]
            assert (event <= cap[:, :, None] + 2.0e-6).all()
            forecasts[key] = event
            if key == "cover":
                weight = cap[:, :, None]
                total = weight.sum(1, keepdims=True)
                equal = event.sum(1, keepdims=True) / total.clip(1.0e-18) * weight
                np.testing.assert_allclose(event.sum(1), equal.sum(1), atol=1.0e-7)
                forecasts["equal"] = equal
                ratio = (event / weight.clip(1.0e-18)).clip(0, 1)
                peer = rotate(z["live"][i])[np.arange(len(i))[:, None], slots] % 5
                forecasts["rotate"] = np.take_along_axis(ratio, peer[:, :, None], 1) * weight
        groups = panels(z, i)
        eligible = np.flatnonzero(n >= 2)
        r, t = z["r"][i], z["tick"][i]
        groups["first"] = eligible[first(r[eligible], t[eligible], -i[eligible])]
        groups["recent"] = np.flatnonzero(z["packets"][i[:, None], slots, :, 0].any((1, 2)))
        for scope, g in groups.items():
            b = g[n[g] >= 2]
            if len(b) < 20:
                continue
            stat = bootstrap(d, r[b])
            for ref, est in forecasts.items():
                if ref == "cover":
                    continue
                for k, task in enumerate(TASKS):
                    if scope != "all" and task != "fire":
                        continue
                    target = y[b, :, k]
                    fresh = forecasts["cover"][b, :, k]
                    old = est[b, :, k]
                    loss = ((target - fresh) ** 2).sum(1) / n[b]
                    base = ((target - old) ** 2).sum(1) / n[b]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            ref=ref,
                            n=len(b),
                            obs=(target.sum(1) / n[b]).mean(),
                            pred=(fresh.sum(1) / n[b]).mean(),
                            base=base.mean(),
                            score=loss.mean(),
                            **stat(base - loss),
                        )
                    )
                    if scope == "all" and task == "fire":
                        print(s, ref, base.mean(), loss.mean(), rows[-1]["low"], rows[-1]["high"], flush=True)
        if s != "strict":
            continue
        for key in ("cover", "raw", "equal", "bound", "direct"):
            frame = forecasts[key][:, :, 2]
            who = frame.argmax(1)
            prob = frame.max(1)
            good = y[np.arange(len(i)), who, 2] > 0
            shot = v["shot"][i, slots[np.arange(len(i)), who]]
            for cut in (0.10, 0.20, 0.30):
                use = eligible[prob[eligible] >= cut]
                b = use[first(r[use], t[use], prob[use])]
                hit = b[good[b]]
                if not len(hit):
                    continue
                assert (shot[hit] <= z["lost"][i[hit], h[hit]]).all()
                stat = bootstrap(d, r[b])
                rows.append(
                    dict(
                        split=s,
                        scope="calls",
                        task="fire",
                        ref=key,
                        n=len(b),
                        eligible=len(np.unique(r[eligible])),
                        cut=cut,
                        pred=prob[b].mean(),
                        obs=good[b].mean(),
                        hits=len(hit),
                        false=len(b) - len(hit),
                        shot_lead=np.median(shot[hit]) / 64,
                        trade_lead=np.median(z["lost"][i[hit], h[hit]]) / 64,
                        one=(shot[hit] >= 64).sum(),
                        **stat(good[b].astype(float)),
                    )
                )
    pd.DataFrame(rows).to_csv(OUT / "magnoliasupport.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
