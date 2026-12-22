"""Kosmochlor. With one armed threat, is somebody covering it?

Use the named threat's outcomes only. Compare defenders who
have a second gun's line to that same threat at the pause with
defenders who do not. Pending requires only later projected
coverage. Available restricts to defenders with a surviving ally.
First uses the first qualifying player per round within each
group. Compare with held Cover and Direct probabilities. Unadjusted
group differences and residuals are descriptive. The groups differ
in location, role, health, weapons and skill. Development only.
"""

import numpy as np
import pandas as pd
from enstatiteangles16 import gap
from enstatitefan16 import local
from kosmochlorscore16 import FILE, OUT, SAVE, collect, development, joint, labels, models, read, support


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    s = support(z, m)
    threat = s["threat"]
    both = (s["ready"].any(3) & threat).any(2)
    pending = (s["pending"].any(3) & threat).any(2)
    single = threat.sum(2) == 1
    live = z["state"][np.arange(len(m))[:, None], local(z), 5][m] > 0
    available = (live.reshape(-1, 2, 5).sum(2) > 1).repeat(5, axis=1)
    y, r, _, _ = labels(z)

    def terms(q, p, w):
        death = (q[:, :, 10:20].reshape(-1, 10, 5, 2).sum(3) * threat).sum(2)
        trade = (p[..., :5].sum(-1) * threat).sum(2)
        answer = (p[..., :5] * s["ready"] * threat[..., None]).sum((2, 3))
        safe = (q[:, :, 10:20:2] * threat).sum(2)
        return dict(
            death=death,
            trade=trade,
            safe=safe,
            answer=answer,
            win=np.where(np.arange(10) < 5, 1 - w[:, None], w[:, None]),
        )

    actual = terms(collect(y[m]), r[m], z["win"][m].astype(float))
    rows = []
    for split in ("strict", "teams", "maps"):
        raw = models(FILE, z, m, split)
        q = {k: v[:, :, :36] for k, v in raw.items() if k in ("cover", "direct")}
        pairs = joint(z, m, split, q)
        with np.load(SAVE) as f:
            rates = f[split + "_base_rates"]
        for k, p in q.items():
            pred = terms(p, raw[k][:, :, 36:].reshape(-1, 10, 5, 6), (pairs[k] * rates).sum(1))
            for tag, use in (
                ("one", single),
                ("available", single & available),
                ("returns", single & available & (threat & s["returning"]).any(2)),
            ):
                d = dict(wide=use & both, tight=use & ~both, single=use & ~both & ~pending, cross=use & ~both & pending)
                names = dict(wide="covered", tight="uncovered", single="neither", cross="pending")
                temp = []
                gap(temp, z, m, fr, d, actual, pred)
                for v in temp:
                    v.update(group=tag, estimate=k, split=split, model=names[v["model"]], ref=names[v["ref"]])
                rows.extend(temp)
    pd.DataFrame(rows).to_csv(OUT / "kosmochlorgap.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
