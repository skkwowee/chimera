"""Andradite. Remember the last fight when another player is hit.

At the current impact find the latest strictly earlier impact in the
same round up to 127 ticks ago, ties by sample order. Its forecast
already prices 36 potential casualty counts at its own +128. Use the
roster visible now to reweight those scenarios. Conditional on each
scenario assume deaths on each side are independent in time given
their count. Estimate the fraction already due by interpolating the
previous model's predicted gun deaths at ticks 8 and 24, and all
deaths at 128. This ignores early nongun timing and is an approximate
likelihood. Never read subsequent casualties to perform the update.

Combine a quarter of this revised value with the current forecast.
Primary is filtered versus current on every impact. Compare to uniform
timing, ruling out impossible counts only, the unadjusted prior, a
reversed timing assignment and using no current read on updates.
Repeat with Prehnite and Dioptase. No refitting to held predictions.
Development only. Uncertainty resamples series holding predictions fixed.
"""

import numpy as np
import pandas as pd
from andraditenet16 import old, path
from prehnitebase16 import path as base
from prehnitescore16 import OUT, SPLIT, boot, data, price, read
from scipy.special import comb


def history(z):
    t = z["t"]
    r = z["r"]
    tick = t["clock"]
    flip = t["order"][:, 0] >= 5
    i = np.arange(len(r))
    key = r.astype("i8") * 10**8 + tick
    unique, orig = np.unique(key, return_index=True)
    k = orig[(unique.searchsorted(key) - 1).clip(0)]
    gap = tick - tick[k]
    ok = (r == r[k]) & (gap >= 1) & (gap < 128)
    k = np.where(ok, k, i)
    reverse = flip != flip[k]
    now = np.where(reverse[:, None], z["count"][:, ::-1], z["count"])
    loss = (z["count"][k] - now).astype(int)
    assert (loss >= 0).all()
    assert (tick[k][ok] < tick[ok]).all()
    np.testing.assert_array_equal(z["y"], np.where(reverse, 1 - z["y"][k], z["y"][k]))
    return k, ok, np.where(ok, gap, 0), reverse, loss


def filter_value(z, history, p, table):
    k, ok, dt, reverse, loss = history
    n = len(k)

    def totals(a):
        return a[k].astype(float).reshape(n, 2, 5).sum(-1)

    early = totals(p["burst"][:, :, 0])
    part = totals(p["burst"].sum(2))
    final = totals(p["death"])

    def elapsed(a, d):
        return ((dt - a) / d).clip(0, 1)[:, None]

    timing = (elapsed(0, 8) * early + elapsed(8, 16) * (part - early) + elapsed(24, 104) * (final - part)) / final.clip(
        1.0e-8
    )
    state = np.arange(36)
    count = np.stack([state % 6, state // 6], 1)[None]
    taken = loss[:, None, :]
    possible = (count >= taken).all(2)
    choose = comb(count, taken).prod(2)
    law = p["count"].astype(float)
    current = (law * table).sum(1)
    prior = np.where(reverse[:, None], 1 - table[k], table[k])

    def update(weight):
        r = law[k] * weight
        a = r.sum(1)
        assert (a > 0).all()
        return np.where(ok, (r * prior).sum(1) / a, current)

    def likelihood(f):
        # Common factors f^taken cancel within each read.
        return choose * ((1 - f[:, None, :].clip(0, 0.999)) ** (count - taken).clip(0)).prod(2)

    revised = update(likelihood(timing))
    pred = dict(current=current, revised=revised)
    for name, v in [
        ("filtered", revised),
        ("uniform", update(likelihood(dt[:, None] / 128))),
        ("swap", update(likelihood(timing[:, ::-1]))),
        ("bound", update(possible)),
        ("naive", update(1.0)),
    ]:
        pred[name] = 0.75 * current + 0.25 * v
    return pred


def main():
    z = data()
    h = history(z)
    _, ok, dt, reverse, loss = h
    same = loss.sum(1) == 0
    masks = dict(
        all=np.arange(len(ok)),
        recent=np.flatnonzero(ok),
        same=np.flatnonzero(ok & same),
        change=np.flatnonzero(ok & ~same),
        early=np.flatnonzero(ok & (dt <= 24)),
        late=np.flatnonzero(dt > 24),
        flip=np.flatnonzero(reverse),
        hold=np.flatnonzero(ok & ~reverse),
    )
    stats = {key: boot(z, i) for key, i in masks.items()}
    rows = []
    for s in SPLIT:
        table = price(z, s)[0]
        for model, where in [("curve", path), ("race", old), ("factor", base)]:
            p = read(z, s, model, where)
            val = filter_value(z, h, p, table)
            for k, b in val.items():
                if k == "filtered":
                    continue
                for name, i in masks.items():
                    a = val["filtered"][i]
                    u = (a - z["y"][i]) ** 2
                    w = (b[i] - z["y"][i]) ** 2
                    rows.append(
                        dict(
                            split=s,
                            scope=name,
                            model=model,
                            ref=k,
                            n=len(i),
                            score=u.mean(),
                            base=w.mean(),
                            shift=abs(a - b[i]).mean(),
                            **stats[name](w - u),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "andraditefilter.csv", index=False, float_format="%.10f")
    print(df.query("split=='strict' and model=='curve' and ref=='current'").to_string(index=False))


if __name__ == "__main__":
    main()
