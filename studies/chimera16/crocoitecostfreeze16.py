"""Move spectator replay decision to the actual kill feed event.
Freeze all geometry on the latest eligible earlier board. Predict the
return within its ORIGINAL horizon, retaining early termination."""

import numpy as np
import pandas as pd
from crocoitecostchain16 import FILE
from crocoitecosttrade16 import EDGE, OUT, TEN, development, g, pair, sample, score, timing, units
from crocoitefrontten16 import at, degrees, events


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(TEN) as b, np.load(EDGE) as e, np.load(FILE) as f:
        q, w, p, make = pair(b, e)
        s = e["s"]
        live = b["live"]
        t, u = timing(z, s, w, p)
        tick = z["t"][s] + 32 + t
        ids, r = np.unique(z["r"][s], return_inverse=True)
        valid = np.flatnonzero(e["y"][:, 8] > 0)
        # Each actual victim appears once per round. Latest board wins.
        order = valid[np.lexsort((s[valid], t[valid], w[valid], r[valid]))]
        j = order[np.unique(10 * r[order] + w[order], return_index=True)[1]]
        assert (t[j] > 0).all()

        def pack(v):
            a = np.zeros((*live.shape, 10))
            a[q, w, p] = v
            return a[q[j], :, p[j]]

        y = e["y"][j, 9]
        ally = (np.arange(10) // 5 == w[j, None] // 5) & (np.arange(10) != w[j, None]) & live[q[j]]
        clock = (100 * z["r"][s[j], None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s[j], None]
        gone = events(z)("dead", 32, 32 + t[j, None], clock) > 0
        ally &= ~gone
        truth = pack(e["y"][:, 7]) * ally * y[:, None]
        np.testing.assert_array_equal(truth.sum(1), y)
        fresh = t[j] <= 16
        plan = units(dict(r=ids), r[j], dict(all=j >= 0, fresh=fresh, stale=~fresh))
        x = at(z, 32)[b["s"]]
        angle = degrees(x)[q[j], :, p[j]]
        near = np.linalg.norm(x[q[j], :, :3] - x[q[j], w[j], None, :3], axis=2)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):

            def norm(a, ally=ally):
                v = a * ally
                return v / v.sum(1, keepdims=True).clip(1e-15)

            a = e[split + "_full"]
            kills = pack(a[:, 7]) * ally
            identity = norm(kills)
            prob = f[split + "_full"][j, 0, None] * identity
            models = dict(
                full=prob,
                product=kills,
                mean=(prob + kills) / 2,
                nearest=norm(np.exp(-near / 500)) * prob.sum(1, keepdims=True),
                aim=norm(np.exp(-angle / 20)) * prob.sum(1, keepdims=True),
            )
            for mode in ("wrong", "static"):
                models[mode] = f[split + "_" + mode][j, 0, None] * identity
            loss = {}
            for name, v in models.items():
                mass = v.sum(1)
                v = norm(v) * mass.clip(0, 1)[:, None]
                loss[name] = np.c_[((v - truth) ** 2).sum(1) + (v.sum(1) - y) ** 2, (v.sum(1) - y) ** 2]
                if name not in ("full", "product", "mean"):
                    continue
                pick = v.argmax(1)
                key = v.max(1)
                for cut in (0.15, 0.25, 0.35, 0.45, 0.5, 0.6, 0.7):
                    sel = np.flatnonzero(key >= cut)
                    order = sel[np.lexsort((w[j[sel]], -key[sel], tick[j[sel]], r[j[sel]]))]
                    first = order[np.unique(r[j[order]], return_index=True)[1]]
                    if not len(first):
                        continue
                    hit = first[truth[first, pick[first]] > 0]
                    gap = u[j[hit]] - t[j[hit]]
                    rows.append(
                        dict(
                            panel="call",
                            split=split,
                            design=name,
                            scope="all",
                            cut=cut,
                            n=len(first),
                            possible=len(np.unique(r[j])),
                            forecast=key[first].mean(),
                            hits=len(hit),
                            pair=y[first].sum(),
                            early=(gap >= 16).sum(),
                            lead=np.median(gap) if len(hit) else np.nan,
                            age=np.median(t[j[first]]),
                        )
                    )
                    if name == "full" and cut == 0.5 and split == "strict":
                        for group in (
                            hit[gap >= 16],
                            first[(y[first] > 0) & (truth[first, pick[first]] == 0)],
                            first[y[first] == 0],
                        ):
                            for a0 in group[:2]:
                                k = j[a0]
                                print(
                                    d.iloc[ids[r[k]]][["demo", "round"]].tolist(),
                                    tick[k],
                                    w[k],
                                    p[k],
                                    pick[a0],
                                    key[a0],
                                    t[k],
                                    u[k] - t[k],
                                    truth[a0].argmax() if y[a0] else -1,
                                )
            score(rows, d, plan, split, "kill", loss, ["named", "return"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitecostfreeze.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
