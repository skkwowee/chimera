"""Piedmontite. Which ally will put the next bullet into the attacker?

At each fresh wound consider every living ally other than the victim
and require a living attacker. Call once per round and filter on first
threshold crossing. The helper's own first gun damage must include the
original attacker by half a second. Simultaneous first targets count
for replay hits. The score study splits them. Spectator only.
"""

import numpy as np
import pandas as pd
from clinozoisitescore16 import common, prices, subset
from piedmontitefocus16 import OUT, align, load, path
from zoisitearm16 import shots


def bank():
    full = load()
    m = full["age"] == 0
    z = subset(full, m)
    for k in ("ear_near", "ear_own", "damage", "edge", "ten_k", "fresh", "here"):
        z[k] = full[k][m]
    z.update({k: v[m] for k, v in align(full).items()})
    with np.load(path("strict", "focus")) as f:
        for k in ("r", "v", "tick", "age"):
            np.testing.assert_array_equal(z[k], f[k][m])
        for k in ("target", "shot", "fast", "live_return", "first"):
            z[k] = f[k][m]
        z["direct"], roll = prices(z, "strict", common(z))
        z["price"] = roll(f["q"][m].astype(float))
    with np.load(path("strict", "free")) as f:
        e = f["target"][m]
        z["ref"] = e / e.sum(2, keepdims=True).clip(1e-10) * f["fast"][m, :, None]
    z["start"] = shots(z)
    return z


def lists():
    z = bank()
    a = z["ten_k"]
    v = z["v"]
    r = np.arange(len(a))
    j = np.arange(10)
    live = z["ten_live"]
    allied = live & (j // 5 == v[:, None] // 5) & (j != v[:, None]) & live[r, a, None]
    quiet = ~z["ear_own"].any(2)
    delay = (~z["loaded"] | (z["wait"] > 8))[r, v, None]
    score = z["target"][r, :, a % 5]
    base = z["ref"][r, :, a % 5]
    for key, cut, mask in [
        ("help", 0.35, allied),
        ("delay", 0.20, allied & delay),
        ("steps", 0.12, allied & quiet & z["ear_near"][:, :, 0].any(2)),
        ("guns", 0.12, allied & quiet & z["ear_near"][:, :, 1].any(2)),
    ]:
        p = np.where(mask, score, -1)
        q = np.where(mask, base, -1)
        ids = np.flatnonzero(p.max(1) >= cut)
        order = ids[np.lexsort((ids, -p.max(1)[ids], z["tick"][ids], z["r"][ids]))]
        i = order[np.r_[True, np.diff(z["r"][order]) != 0]]
        h = p[i].argmax(1)
        other = q[i].argmax(1)
        u = v[i]
        foe = a[i]
        d = z["damage"][i, h, foe % 5]
        success = (d <= 32) & (z["damage"][i, h].min(1) == d)
        prev = z["damage"][i, other, foe % 5]
        ok = (prev <= 32) & (z["damage"][i, other].min(1) == prev)
        loss = z["ten_death"][i, u]
        kill = z["frag"][i, h, foe % 5]
        trade = (kill <= 128) & (kill > loss) & (z["frag"][i, foe, u % 5] == loss)
        yield dict(
            z=z,
            key=key,
            cut=cut,
            i=i,
            h=h,
            a=foe,
            v=u,
            rounds=np.unique(z["r"][mask.any(1)]).size,
            p=p[i, h],
            base=q[i, h],
            other=ok,
            changed=h != other,
            ok=success,
            lead=d,
            alive=d < loss,
            first=z["start"][i, h],
            before=d < z["start"][i, u],
            trade=trade,
            lived=z["ten_death"][i, h] > 128,
        )


def main():
    rows = []
    for g in lists():
        z, i, ok = g["z"], g["i"], g["ok"]
        valid = ok & g["alive"] & g["before"]
        rows.append(
            dict(
                task=g["key"],
                cut=g["cut"],
                rounds=g["rounds"],
                calls=len(i),
                coverage=len(i) / g["rounds"],
                hits=ok.sum(),
                miss=(~ok).sum(),
                pred=g["p"].mean(),
                rate=ok.mean(),
                other=g["other"].sum(),
                switched=g["changed"].sum(),
                first=np.median(g["first"][ok]) / 64,
                hit=np.median(g["lead"][ok]) / 64,
                early=(ok & (g["first"] >= 16) & (g["first"] <= 32)).sum(),
                alive=(ok & g["alive"]).sum(),
                protect=valid.sum(),
                trade=(ok & g["trade"]).sum(),
                survive=(ok & g["lived"]).sum(),
                won=z["win"][i[ok]].sum(),
                price=z["price"][i[ok]].mean(),
            )
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "piedmontitecalls.csv", index=False, float_format="%.9f")
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
