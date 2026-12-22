"""Anorthite. Score specific damage forecasts with time to spare.

First damage on this pair must occur in ticks 33 to 128. Early hits
on this pair are misses. Late safe requires killing that target and
surviving as well. The subtraction control clips the difference of
two independent heads to the unit interval. It does not supply
survival. Per-pause losses and first calls per round. Spectator only.
"""

import numpy as np
import pandas as pd
from anorthitelead16 import MAIN, SPLITS, TEST, labels
from anorthitelead16 import path as timed
from anorthitenet16 import path
from axiniteprice16 import OUT, bootstrap, data, development, interactions, opposing, read


def main():
    z = data()
    d = development()[0]
    rows = []
    y = labels(z)
    screen = z["edge"][..., 13].astype(bool)
    back = screen.reshape(-1, 2, 5, 5)[:, ::-1].transpose(0, 1, 3, 2).reshape(screen.shape)
    for s in SPLITS:
        mirror = interactions(z, read(z, path(s, "mirror")))
        mirror[..., 1] = (mirror[..., 1] - mirror[..., 0]).clip(0, 1)
        models = {"subtract": mirror}
        models.update({k: interactions(z, read(z, timed(s, k))) for k in MAIN + (TEST if s == "strict" else ())})
        for scope, m in dict(all=z["valid"], cold=opposing(z), obscured=z["valid"] & ~screen & ~back).items():
            ok = m.any((1, 2))
            stat = bootstrap(d, z["r"][ok])

            def error(p, m=m, ok=ok):
                return (((p - y) ** 2 * m[..., None]).sum((1, 2)) / m.sum((1, 2))[:, None].clip(1))[ok]

            risks = {k: error(v) for k, v in models.items()}
            for b in models:
                if b == "hazard":
                    continue
                for j, task in [(1, "hit"), (2, "safe")]:
                    if b == "subtract" and j == 2:
                        continue
                    va, vb = risks["hazard"][:, j], risks[b][:, j]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            model="hazard",
                            ref=b,
                            n=len(va),
                            base=vb.mean(),
                            score=va.mean(),
                            **stat(vb - va),
                        )
                    )
            for k in models:
                for c, task, cut, clock in [(1, "hit", 0.15, "damage"), (2, "safe", 0.06, "damage")]:
                    if k == "subtract" and c == 2:
                        continue
                    q = np.where(m, models[k][..., c], -1).reshape(len(m), -1)
                    best = q.argmax(1)
                    prob = q.max(1)
                    eligible = np.flatnonzero(prob >= cut)
                    ix = eligible[np.lexsort((eligible, -prob[eligible], z["tick"][eligible], z["r"][eligible]))]
                    if not len(ix):
                        continue
                    i = ix[np.r_[True, np.diff(z["r"][ix]) != 0]]
                    j = best[i] // 5
                    h = best[i] % 5
                    target = y[i, j, h, c]
                    lead = z[clock][i, j, h][target]
                    assert (lead <= 128).all() and (lead > 32).all()
                    win = z["win"][i] == (z["side"][i] == j // 5)
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            model=k,
                            ref="alerts",
                            n=len(i),
                            rounds=len(np.unique(z["r"][ok])),
                            cut=cut,
                            mean=prob[i].mean(),
                            hits=target.sum(),
                            misses=(~target).sum(),
                            early=(z[clock][i, j, h] <= 32).sum(),
                            median=np.median(lead) / 64 if len(lead) else np.nan,
                            half=(lead >= 32).sum(),
                            second=(lead >= 64).sum(),
                            won=win[target].sum(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "anorthitetiming.csv", index=False, float_format="%.10f")
    print(df.query("task=='hit' and ref=='unconditional' and scope=='all' and model=='hazard'").iloc[:, :11])


if __name__ == "__main__":
    main()
