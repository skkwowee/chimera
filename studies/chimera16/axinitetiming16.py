"""Axinite. Does current pair geometry beat its recent history?

One score per pause averages over all live pairs. Calls require
a minimum probability and include every miss. Lead starts at
the pause. Cold excludes both original parties and dyads with
gun damage in the previous half second. Spectator only.
"""

import numpy as np
import pandas as pd
from axiniteprice16 import OUT, bootstrap, data, development, interactions, opposing, path, read
from axinitetime16 import MAIN, SPLITS, TEST
from axinitetime16 import path as timed


def main():
    z = data()
    d = development()[0]
    rows = []
    y = z["edge_y"]
    for s in SPLITS:
        models = {k: interactions(z, read(z, path(s, k))) for k in ("directed", "flat")}
        models.update({k: interactions(z, read(z, timed(s, k))) for k in MAIN + (TEST if s == "strict" else ())})
        for scope, m in dict(all=z["valid"], cold=opposing(z)).items():
            ok = m.any((1, 2))
            stat = bootstrap(d, z["r"][ok])

            def error(p, m=m, ok=ok):
                return (((p - y) ** 2 * m[..., None]).sum((1, 2)) / m.sum((1, 2))[:, None].clip(1))[ok]

            risks = {k: error(v) for k, v in models.items()}
            comparisons = [("snapshot", "stale"), ("mirror", "companion")] + [
                ("directed", k) for k in models if k != "directed"
            ]
            for a, b in comparisons:
                if a not in risks:
                    continue
                for j, task in enumerate(("fast", "hit", "kill", "safe", "trade", "trade_safe")):
                    va, vb = risks[a][:, j], risks[b][:, j]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            model=a,
                            ref=b,
                            n=len(va),
                            base=vb.mean(),
                            score=va.mean(),
                            **stat(vb - va),
                        )
                    )
            for k in ("directed", "flat", "snapshot", "stale"):
                for c, task, cut, clock in [
                    (1, "hit", 0.25, "damage"),
                    (3, "safe", 0.15, "frag"),
                    (5, "trade_safe", 0.04, "counter"),
                ]:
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
                    assert (lead <= 128).all() and (lead > 0).all()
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
                            median=np.median(lead) / 64 if len(lead) else np.nan,
                            half=(lead >= 32).sum(),
                            second=(lead >= 64).sum(),
                            won=win[target].sum(),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "axinitetiming.csv", index=False, float_format="%.10f")
    print(df.query("task=='hit' and ref=='stale' and scope=='all' and model=='snapshot'").iloc[:, :11])


if __name__ == "__main__":
    main()
