"""Unakite. Matched clocks and model on the same development ties.
Primary pair Brier includes a null for no named gun kill on the first
net change within two seconds. Count each observation equally. The
conditional score and rank are diagnostics only on true named events.
Only the retrospective clean subset conditions on future gunfire.
For quiet, exclude recent shot or opposing gun damage for any survivor
other than the player who just tied. Series resampling holds fits fixed.
"""

import numpy as np
import pandas as pd
from rubymove16 import path as ruby
from rubyscore16 import SPLITS, bootstrap, development, first, load, rate, targets, unpack
from rubyscore16 import read as source
from unakitenet16 import MAIN, OUT, TEST, path, previous


def read(z, s, key):
    return source(z, s, key, path)


def contacts(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    start, end = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    n = len(start)
    nextact = np.full((n, 10), 129, int)
    recent = np.zeros((n, 10), bool)
    for b, (a, h) in enumerate(zip(start, end, strict=True)):
        _, tick, u, v, gun, kind, hp = ev[a:h].T
        lag = tick - z["tick"][b]
        ok = (u >= 0) & (gun > 0)
        hurt = ok & (v >= 0) & (u // 5 != v // 5) & (kind == 0) & (hp > 0)
        for who, valid in ((u, (ok & (kind == 2)) | hurt), (v, hurt)):
            pre = valid & (lag <= 0) & (lag > -32)
            recent[b, who[pre]] = True
            post = valid & (lag > 0) & (lag <= 128)
            np.minimum.at(nextact[b], who[post], lag[post])
    return recent, nextact


def panels(z, t, i, prev):
    j = prev[i]
    g = np.flatnonzero(i != j)
    assert t["even"][i[g]].all()
    age = z["tick"][i] - z["tick"][j]
    a = first(z["r"][i[g]], z["tick"][i[g]], -g)
    recent, nxt = contacts(z)
    quiet = ~(recent[i] & z["live"][i] & (np.arange(10) != z["i"][i, None])).any(1)

    def valid(b):
        x = z["past"][b]
        jump = np.linalg.norm(np.diff(x[:, :, :, :3], axis=1), axis=-1)
        bad = (jump > np.array([200, 100, 100])[None, :, None]).any(1) | (x[..., 5] <= 0).any(1)
        return ~(bad & z["live"][b]).any(1)

    return dict(
        matched=g,
        first=g[a],
        fast=g[age[g] < 64],
        slow=g[age[g] >= 64],
        guard=g[valid(i[g]) & valid(j[g])],
        quiet=g[quiet[g]],
        clean=g[nxt[i[g]].min(1) >= 64],
        named=g[t["source"][i[g]] < 10],
    )


def score(z, t, i, q, w):
    loss = rate(z, t, i, q, w)
    pair = unpack(q)[:, :, :, :5].sum((1, 4)).reshape(-1, 50).astype(float)
    mass = pair.sum(1)
    named = t["source"][i] < 10
    goal = np.where(named, t["victim"][i] * 5 + t["source"][i] % 5, 50)
    cond = pair / mass[:, None].clip(1.0e-20)
    loss["occurrence"] = (mass - named) ** 2
    loss["conditional"] = 1 + (cond**2).sum(1) - 2 * cond[np.arange(len(i)), goal.clip(max=49)]
    loss["rank"] = (pair.argmax(1) != goal).astype(float)
    loss["null"] = 1 + (pair**2).sum(1) + (1 - mass) ** 2 - 2 * np.c_[pair, 1 - mass][np.arange(len(i)), goal]
    np.testing.assert_allclose(loss.pop("null"), loss["pair"], atol=1e-6)
    return loss


def main():
    z, _ = load()
    t = targets(z)
    prev = previous(z)
    d = development()[0]
    rows = []
    for s in SPLITS:
        pool = {}
        keys = MAIN + (TEST if s == "strict" else ())
        for key in keys:
            i, q, w = read(z, s, key)
            if key == "fresh":
                j, x, v = source(z, s, "motion", ruby)
                for a, b in ((i, j), (q, x), (v, w)):
                    np.testing.assert_array_equal(a, b)
            pool[key] = score(z, t, i, q, w)
        for scope, g in panels(z, t, i, prev).items():
            stat = bootstrap(d, z["r"][i[g]])
            for task in pool["fresh"]:
                if (scope == "named") != (task in ("conditional", "rank")):
                    continue
                if scope not in ("matched", "named") and task not in ("pair", "win", "traded"):
                    continue
                for model, ref in [("fresh", k) for k in keys[1:]] + [(k, "prior") for k in keys[2:]]:
                    if ref != "prior" and task not in (
                        "pair",
                        "occurrence",
                        "win",
                        "conditional",
                        "rank",
                        "traded",
                        "both",
                    ):
                        continue
                    a = pool[ref][task][g]
                    b = pool[model][task][g]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            model=model,
                            ref=ref,
                            n=len(g),
                            base=a.mean(),
                            score=b.mean(),
                            **stat(a - b),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "unakitescore.csv", index=False, float_format="%.10f")
    print(df.query("scope=='matched' and task=='pair' and ref=='prior'").to_string(index=False))


if __name__ == "__main__":
    main()
