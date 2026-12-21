"""Health conditional on still being alive after three seconds.

Use exact poses at three seconds or earlier round end. Compare against
subtracting damage messages. Keep death events authoritative. The injury itself
is already reflected in the initial HP. Predictions never use observed
loss times, damage or subsequent poses at inference.
"""

import numpy as np
import pandas as pd
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from ripplegrid16 import read
from scipy.linalg import solve
from scipy.special import expit
from volleyfirst16 import folds
from weavefit16 import SPLITS, bank
from weavegrid16 import load


def health(t):
    old = t["now"][:, :, 5].astype(float)
    hp = old.copy()
    ev = np.load(OUT / "popfire-local.npz")["events"]
    ev = ev[(ev[:, 3] >= 0) & (ev[:, 5] == 0) & (ev[:, 6] > 0)]
    for k, (r, tick) in enumerate(zip(t["r"], t["tick"], strict=True)):
        a, b = np.searchsorted(ev[:, 0], [r, r + 1])
        item = ev[a:b]
        after = (item[:, 1] > tick) & (item[:, 1] <= tick + 192)
        np.subtract.at(hp[k], item[after, 3], item[after, 6])
    hp[t["lag"] <= 192] = 0
    hp = hp.clip(min=0)
    with np.load(OUT / "refugegrid-local.npz") as f:
        g = f["x"]
        at = np.where(f["off"] == 0)[0][0]
        u = np.arange(len(g))
        valid = (g[u, at, f["i"], 5] > 0) & (g[u, at, f["j"], 5] > 0)
        np.testing.assert_array_equal(g[valid, at], t["now"])
        check = g[valid, np.where(f["off"] == 192)[0][0], :, 5]
    with np.load(OUT / "weaveend-local.npz") as f:
        for key in ["r", "tick"]:
            np.testing.assert_array_equal(f[key], t[key])
        check = np.where(t["remaining"][:, None] < 192, f["hp"], check)
    yes = old > 0
    bad = yes & (hp != check)
    assert np.all(check <= old)
    survived = yes & (t["lag"] > 192)
    fallback = survived & (check <= 0)
    print("damage reconstruction mismatches", bad.sum(), "pose fallback", fallback.sum())
    result = np.where(fallback, hp, np.where(survived, check, 0))
    return result / 100, yes, bad


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    g = load(t)
    r = t["r"]
    hp, yes, bad = health(t)
    cur = t["now"][:, :, 5] / 100.0
    loss = t["lag"] <= 192
    future = g["live"] & ~loss
    a, j = np.where(future)
    feat = np.concatenate([g["base"], g["current"]], axis=2).astype(float)
    feat = np.concatenate([np.ones((*cur.shape, 1)), feat], axis=2)
    train = feat[a, j]
    amount = (cur - hp)[a, j]
    rows = []
    for split in SPLITS:
        use, groups = folds(d, r, n, split)
        pred = np.zeros_like(cur)
        for tr, te in groups:
            select = tr[a]
            x = train[select]
            weight = solve(x.T @ x + np.eye(x.shape[1]) * 8, x.T @ amount[select], assume_a="pos")
            pred[te] = (cur[te] - feat[te] @ weight).clip(min=0, max=cur[te])
        np.savez(OUT / f"weavehealth-{split}-local.npz", r=r, tick=t["tick"], use=use, hp=hp, forecast=pred)
        z = bank(split, t)
        np.testing.assert_array_equal(z["use"], use)
        survive = expit(-z["plain"]) * g["live"]
        for name, mask in dict(
            all=g["live"], duel=g["involved"], others=g["live"] & ~g["involved"], conditional=future
        ).items():
            ix = use & mask.any(1)
            prob = survive if name != "conditional" else np.ones_like(cur)

            def score(values, mask=mask, ix=ix, prob=prob):
                err = (100 * (hp - values * prob)) ** 2
                return (err * mask).sum(1)[ix] / mask[ix].sum(1)

            old = score(cur)
            new = score(pred)
            stat = compare(d.iloc[r[ix]], old - new, np.ones(len(old)) / len(old))
            rows.append(
                dict(
                    split=split,
                    scope=name,
                    n=len(old),
                    base=old.mean(),
                    score=new.mean(),
                    gain=(old - new).mean(),
                    observable=(yes[ix] & mask[ix]).sum(),
                    mismatches=(bad[ix] & mask[ix]).sum(),
                    **stat,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "weavehealth.csv", index=False)
    print(
        df.query("split=='strict'")[["scope", "n", "base", "score", "gain", "series_low", "series_high"]]
        .round(5)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
