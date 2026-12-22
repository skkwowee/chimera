"""Piedmontite. Score coherent first damage and two-second exchanges.

Primary per-player score at +32 is squared error summed over five
possible victims and no hit. Compare to Free, normalized to its own
any-hit estimate, and to marginal expected error over just the five
targets before normalization. Simultaneous first hits split the mass.
The seven-way score distinguishes no shot from an unrewarded shot.
A hit without a logged shot is counted as a hit. Development only.
"""

import numpy as np
import pandas as pd
from clinozoisitescore16 import OUT, bootstrap, costs, development, predict, prices_by_age, read
from clinozoisitescore16 import truth as gold
from ilmeniteten16 import indices
from piedmontitefocus16 import SPLITS, TEST, load, path, truth


def errors(shot, fast, a, y, v):
    raw = ((a - y) ** 2).sum(2)
    total = a.sum(2)
    mass = fast.clip(0, 1)
    cond = a / total[..., None].clip(1e-20)
    joint = cond * mass[..., None]
    target = ((joint - y) ** 2).sum(2)
    miss = (mass - y.sum(2)) ** 2
    risk = target + miss
    fired = np.maximum(shot, mass)
    other = (fired - mass - (v - y.sum(2))) ** 2 + (fired - v) ** 2
    pos = cond.argmax(2)
    exact = np.take_along_axis(y, pos[..., None], axis=2)[..., 0]
    return dict(first_hit=risk, sequence=target + other, raw=raw, fast=miss, shot=(shot - v) ** 2, wrong=1 - exact)


def main():
    z = load()
    live = z["ten_live"]
    y = truth(z)
    obs = gold(z)
    v = np.maximum(y.sum(2), obs["shot"])
    i = np.arange(10)
    mate = (i // 5 == z["side"][:, None]) & (i != z["v"][:, None])
    quiet = ~z["ear_own"].any(2)
    rival = indices(live)
    d = development()[0]
    groups = {}
    row = {}
    for age in (32, 0, 16):
        ix = z["age"] == age
        row[age] = (ix, bootstrap(d, z["r"][ix]))
        for name, m in dict(
            players=live, helper=live & mate, quiet=live & mate & quiet, engaged=live & (y.sum(2) > 0)
        ).items():
            use = m & ix[:, None]
            groups[age, name] = (use, bootstrap(d, z["r"][np.where(use)[0]]))
    rows = []
    for s in SPLITS:
        rates = prices_by_age(z, s)
        for k in ("focus", "free") + (TEST + ("wrong",) if s == "strict" else ()):
            file = path(s, k if k != "wrong" else "focus")
            o = read(z, file)
            with np.load(file) as f:
                a = f["target"].astype(float)
            if k == "wrong":
                # Rotate the rival identity only. Every shooter keeps their hit mass.
                rev = np.concatenate([rival[:, 5:], rival[:, :5]], 1) % 5
                idx = np.repeat(rev.reshape(len(a), 2, 5), 5, axis=1)
                a = np.take_along_axis(a, idx, axis=2) * z["valid"]
            if k != "free":
                np.testing.assert_allclose(a.sum(2)[live], o["fast"][live], atol=1e-6)
            err = errors(o["shot"], o["fast"], a, y, v)
            c = costs(z, obs, predict(z, o, rates))
            if k == "focus":
                best, score = err, c
                continue
            for (age, group), (m, stat) in groups.items():
                for task, value in err.items():
                    if (task == "wrong") != (group == "engaged") or (k == "wrong" and task in ("shot", "fast")):
                        continue
                    aa, bb = best[task][m], value[m]
                    rows.append(
                        dict(
                            split=s,
                            age=age,
                            scope=group,
                            ref=k,
                            task=task,
                            n=len(aa),
                            brier=aa.mean(),
                            base=bb.mean(),
                            **stat(bb - aa),
                        )
                    )
            if k == "wrong":
                continue
            for age, (m, stat) in row.items():
                for task in ("first", "trader", "live_return", "counts", "swing", "win", "direct", "hit"):
                    aa, bb = score[task][m], c[task][m]
                    rows.append(
                        dict(
                            split=s,
                            age=age,
                            scope="pauses",
                            ref=k,
                            task=task,
                            n=len(aa),
                            brier=aa.mean(),
                            base=bb.mean(),
                            **stat(bb - aa),
                        )
                    )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "piedmontiteaim.csv", index=False, float_format="%.10f")
    print(out.query("scope=='players' and task=='first_hit' and ref=='free' and age==32").to_string(index=False))


if __name__ == "__main__":
    main()
