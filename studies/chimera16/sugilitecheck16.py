"""Sugilite. Sum individual action Brier over all ten slots.

Evaluate known start eligibility, including mean loss per living
outside-radius player for Join (zero if none eligible). Score continuous count imbalances
separately. Bootstrap series with frozen development fits.
"""

import pandas as pd
from anatasescore16 import read as raw
from iolitescore16 import data, record, scope
from sugilitebank16 import TASK
from sugilitemove16 import TEST, path
from sugilitenet16 import OUT, SPLIT, add


def movement(z, s, k, fn=path):
    return raw(z, s, k, fn) / 65535


def scores(z, q, direct=False):
    p = q[..., 8:16] if direct else q[..., :8]
    y = z["actions"].reshape(p.shape)
    d = p - y
    loss = (d**2).sum((1, 2))
    side = d.sum(2)
    gap = (side[:, 0] - side[:, 1]) ** 2
    out = {k: loss[:, j] for j, k in enumerate(TASK)}
    for j in (0, 2, 4, 5):
        out[TASK[j] + "_net"] = gap[:, j]
    use = ((z["main"][:, :, 3] > 600) & (z["pos"][:, 2, :, 5] > 0)).reshape(*p.shape[:3])
    assert not (p[..., 2] * (~use)).any() and not (y[..., 2] & ~use).any()
    out["possible"] = loss[:, 2] / use.sum((1, 2)).clip(1)
    return out


def main():
    rows = []
    z = add(data())
    use = scope(z)
    cut = dict(pre=use["once"] & ~z["post"], post=use["once"] & z["post"])
    for s in SPLIT:
        a = movement(z, s, "pool")
        q = scores(z, a)
        d = scores(z, a, True)
        record(rows, z, s, "pool", "head", q, d, {**use, **cut})
        for k in ("solo", "still") + (TEST if s == "strict" else ()):
            v = movement(z, s, k)
            record(rows, z, s, "pool", k, q, scores(z, v, k == "direct"), use)
            if k in ("solo", "still"):
                record(rows, z, s, "head", k + "_head", d, scores(z, v, True), use)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "sugilitecheck.csv", index=False, float_format="%.10f")
    print(df.query("scope=='all' and task=='join' and ref=='head'").to_string(index=False))


if __name__ == "__main__":
    main()
