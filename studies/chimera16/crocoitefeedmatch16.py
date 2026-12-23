"""Replay the exact Cost feed clocks with fresh geometry and age.
Use the same victim, killer, deadline and return labels as Freeze."""

import numpy as np
import pandas as pd
from crocoitecostchain16 import FILE as CHAIN
from crocoitecosttrade16 import EDGE, TEN, timing
from crocoitecosttrade16 import sample as oldsample
from crocoitefeedclock16 import FILE, GRID
from crocoitefeedscore16 import OUT, development, first, g, norm, pack, sample, score, units
from crocoitefrontten16 import events


def main():
    z = sample()
    d = development()[0]
    old = oldsample()
    rows = []
    with np.load(TEN) as b, np.load(EDGE) as e, np.load(CHAIN) as chain, np.load(FILE) as f:
        q, w, p, s = b["q"][e["ix"]], e["w"], e["p"], e["s"]
        t, u = timing(old, s, w, p)
        tick = old["t"][s] + 32 + t
        r = old["r"][s]
        valid = np.flatnonzero(e["y"][:, 8] > 0)
        order = valid[np.lexsort((s[valid], t[valid], w[valid], r[valid]))]
        j = order[np.unique(10 * r[order] + w[order], return_index=True)[1]]
        key = z["r"] * 10 + z["w"]
        assert len(np.unique(key)) == len(key)
        ix = np.argsort(key)[np.searchsorted(np.sort(key), 10 * r[j] + w[j])]
        for name, v in dict(t=tick, w=w, p=p, r=r).items():
            np.testing.assert_array_equal(z[name][ix], v[j])

        def gather(v):
            cube = np.zeros((*b["live"].shape, 10))
            cube[q, w, p] = v
            return cube[q[j], :, p[j]]

        ally = (np.arange(10) // 5 == w[j, None] // 5) & (np.arange(10) != w[j, None]) & b["live"][q[j]]
        clock = (100 * r[j, None].astype(np.int64) + np.arange(10)) * 10**7 + old["t"][s[j], None]
        ally &= events(old)("dead", 32, 32 + t[j, None], clock) == 0
        truth = gather(e["y"][:, 7]) * ally * e["y"][j, 9, None]
        ids, rid = np.unique(r[j], return_inverse=True)
        age = t[j]
        duration = 96 - age
        n = len(key)
        fresh = pack(f, f["lag"], n)[ix]
        np.testing.assert_array_equal((fresh > 0) & (fresh <= duration[:, None]), truth)
        active = pack(f, np.ones(len(f["q"])), n)[ix].any(1) & (duration > 0)
        plan = units(
            dict(r=ids), rid, dict(all=j >= 0, live=active, recent=active & (age <= 16), older=active & (age > 16))
        )
        # Interpolate only by the known remaining budget, never the actual end.
        grid = np.r_[0, GRID]
        lo = np.searchsorted(grid, duration, "right").clip(1, len(grid) - 1) - 1
        alpha = (duration - grid[lo]) / (grid[lo + 1] - grid[lo])
        for split, _ in g.clocks(d, dict(r=np.array([], int)), old["r"]):
            kills = gather(e[split + "_full"][:, 7]) * ally
            prior = chain[split + "_full"][j, 0, None] * kills / kills.sum(1, keepdims=True).clip(1e-15)
            pred = dict(freeze=prior, mean=(prior + kills) / 2)
            for mode in ("full", "static", "stale"):
                pred0 = f[split + "_" + mode]
                c = np.stack([pack(f, v, n)[ix] for v in np.c_[np.zeros(len(pred0)), pred0].T], 1)
                a = np.arange(len(j))
                pred[mode] = c[a, lo] * (1 - alpha[:, None]) + c[a, lo + 1] * alpha[:, None]
                if mode == "full":
                    pred["fixed"] = c[:, -1]
            loss = {}
            for name, v in pred.items():
                v = norm(v)
                delta = v - truth
                loss[name] = np.c_[(delta**2).sum(1) + delta.sum(1) ** 2, delta.sum(1) ** 2]
                keyprob = v.max(1)
                pick = v.argmax(1)
                correct = truth[np.arange(len(j)), pick]
                for cut in (0.35, 0.5, 0.65):
                    sel = first(rid, tick[j], keyprob >= cut, keyprob)
                    good = sel[correct[sel] > 0]
                    gap = (u[j] - t[j])[good]
                    rows.append(
                        dict(
                            panel="call",
                            scope="all",
                            split=split,
                            design=name,
                            n=len(sel),
                            cut=cut,
                            forecast=keyprob[sel].mean(),
                            hits=len(good),
                            pair=truth[sel].sum(),
                            lead=np.median(gap),
                            early=(gap >= 16).sum(),
                        )
                    )
            score(rows, d, plan, split, "paired", loss, ["named", "return"], "full")
    pd.DataFrame(rows).to_csv(OUT / "crocoitefeedmatch.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
