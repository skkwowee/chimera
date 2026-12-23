"""Name the teammate returning fire on the exact killer. All three slots
are fixed before either kill. Unconditional score includes no trade."""

import numpy as np
import pandas as pd
from crocoitecostchain16 import FILE
from crocoitecostnet16 import rotate
from crocoitecosttrade16 import EDGE, OUT, TEN, development, g, pair, sample, score, timing, units
from crocoitefrontten16 import at, degrees


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(TEN) as b, np.load(EDGE) as e, np.load(FILE) as f:
        q, w, p, make = pair(b, e)
        s = e["s"]
        live = b["live"]
        tick = z["t"][s] + 32
        ids, r = np.unique(z["r"][s], return_inverse=True)
        t, u = timing(z, s, w, p)
        y = e["y"][:, 9] > 0
        a = np.arange(10)
        ally = (a // 5 == w[:, None] // 5) & (a != w[:, None]) & live[q]
        x = at(z, 32)[b["s"]]
        degree = degrees(x)[q, :, p]
        dist = np.linalg.norm(x[q, :, :3] - x[q, p, None, :3], axis=2)
        near = np.linalg.norm(x[q, :, :3] - x[q, w, None, :3], axis=2)

        def cube(v):
            mat = np.zeros((*live.shape, 10))
            mat[q, w, p] = v
            return mat

        # The teammate must kill this opponent, strictly after the first death.
        true = cube(e["y"][:, 7])[q, :, p] * y[:, None] * ally
        np.testing.assert_array_equal(true.sum(1), y)
        choice = ally.sum(1) > 1
        plan = units(dict(r=ids), r, dict(all=q >= 0, choice=choice))
        named = units(dict(r=ids), r, dict(trade=y, choice=choice & y))
        donor = rotate(live)[q, p]
        row = np.arange(len(q))
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            a = make(split, "full")
            old = e[split + "_full"]
            kills = cube(old[:, 7])
            risk = (old[:, 8] + kills[q, p, w]) / 2
            prob = (a["product"] + risk * f[split + "_full"][:, 0]) / 2
            base = kills[q, :, p]
            models = dict(
                full=base,
                wrong=kills[q, :, donor],
                aim=np.exp(-degree / 20),
                nearest=np.exp(-dist / 500),
                buddy=np.exp(-near / 500),
                uniform=np.ones_like(base),
            )
            for k in ("none", "mute"):
                models[k] = cube(e[split + "_" + k][:, 7])[q, :, p]
            forecasts = {}
            identities = {}
            for name, v in models.items():
                v = v * ally
                cond = v / v.sum(1, keepdims=True).clip(1e-16)
                pred = cond * prob[:, None]
                pick = cond.argmax(1)
                correct = true[row, pick]
                forecasts[name] = (((pred - true) ** 2).sum(1) + (pred.sum(1) - y) ** 2)[:, None]
                identities[name] = np.c_[1 - correct, ((cond - true) ** 2).sum(1)]
                for cut in (0.05, 0.1, 0.15, 0.2, 0.25):
                    key = pred[row, pick]
                    sel = np.flatnonzero(key >= cut)
                    order = sel[np.lexsort((p[sel], w[sel], s[sel], -key[sel], tick[sel], r[sel]))]
                    first = order[np.unique(r[order], return_index=True)[1]]
                    if not len(first):
                        continue
                    hit = first[correct[first] > 0]
                    rows.append(
                        dict(
                            panel="call",
                            split=split,
                            design=name,
                            scope="all",
                            cut=cut,
                            n=len(first),
                            possible=len(ids),
                            forecast=key[first].mean(),
                            hits=len(hit),
                            pair=y[first].sum(),
                            death=e["y"][first, 8].sum(),
                            early=(t[hit] >= 16).sum(),
                            lead=np.median(t[hit]) if len(hit) else np.nan,
                            back=np.median(u[hit]) if len(hit) else np.nan,
                        )
                    )
                    if name == "full" and cut == 0.1 and split == "strict":
                        for group in (
                            hit[t[hit] >= 16],
                            first[y[first] & (correct[first] == 0)],
                            first[(~y[first]) & (e["y"][first, 8] > 0)],
                            first[e["y"][first, 8] == 0],
                        ):
                            for j in group[:2]:
                                print(
                                    d.iloc[ids[r[j]]][["demo", "round"]].tolist(),
                                    tick[j],
                                    w[j],
                                    p[j],
                                    pick[j],
                                    key[j],
                                    t[j],
                                    u[j],
                                    true[j].argmax() if y[j] else -1,
                                )
            score(rows, d, plan, split, "joint", forecasts, ["sum"], "full")
            score(rows, d, named, split, "identity", identities, ["error", "sum"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitecosttrio.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
