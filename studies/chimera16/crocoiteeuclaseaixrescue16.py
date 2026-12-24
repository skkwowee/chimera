"""At a nonlethal hit, forecast a teammate's movement, return damage and death."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixburst16 import OUT, compare, fit, rounds, unit
from crocoiteeuclaseaixfit16 import data, folds
from crocoiteeuclasequiverassist16 import store


def main(audit=None):
    b, d, src, n, _ = data()
    with np.load(store("land")) as a, np.load(store("ally")) as z, np.load(store("ray")) as ray:
        keep = z["defensive"] & (a["lag"][z["i"]] == 0) & np.isin(a["r"][z["i"]], n["r"])
        i, j = z["i"][keep], z["j"][keep]

        r = a["r"][i]
        x = a["pose"].astype(float)
        g = a["g"][i]
        live = x[i, -1, :, 0] > 0
        wrong = g.copy()
        for offset in range(4, 0, -1):
            slot = (g + offset) % 5 + 5 * (g // 5)
            wrong = np.where(live[np.arange(len(i)), slot], slot, wrong)
        pos = x[i, -1, j, 2:5]
        direction = unit(x[i, -1, g, 2:5] - pos)
        future = np.zeros((len(i), 8))
        for rid, start, _, frames, _ in rounds(d):
            h = np.flatnonzero(r == rid)
            t = a["tick"][i[h]] - start
            np.testing.assert_allclose(frames[t, j[h], 2:5], pos[h], atol=1e-4)
            inside = t + 64 < len(frames)
            future[h[inside]] = frames[t[inside] + 64, j[h[inside]], :8]
        delta = ((future[:, 2:5] - pos) * direction).sum(1)
        targets = dict(advance=(future[:, 0] > 0) & (delta >= 40), aid=z["y"][keep, 0], death=a["lost"][i, j] <= 128)

        def exposure(source):
            gap = np.linalg.norm(x[i, -1, source, 2:5] - pos, axis=1)
            clear = ray["wall0"][i, j, source] & ~ray["smoke0"][i, j, source]
            focus = np.exp(-ray["angle0"][i, j, source] / 10)
            back = np.exp(-ray["angle0"][i, source, j] / 10)
            return np.c_[np.exp(-gap / 800), clear, focus, clear * focus, clear * back]

        base = np.c_[z["base"][keep], z["range"][keep, 1], a["damage"][i] / 100, ray["flash0"][i, j].clip(0, 1)]
        motion = np.c_[base, z["motion"][keep, 1:], z["action"][keep]]
        core = np.c_[motion, exposure(g)]
        models = dict(
            base=base,
            motion=motion,
            source=core,
            wrong=np.c_[motion, exposure(wrong)],
            history=np.c_[core, z["past"][keep], z["motion"][keep, 0]],
        )
        pooled = np.zeros_like(exposure(g))
        for slot in range(10):
            valid = live[np.arange(len(i)), slot] & (slot // 5 != j // 5)
            pooled = np.maximum(pooled, exposure(np.full_like(g, slot)) * valid[:, None])
        models.update(
            pool=np.c_[motion, pooled], joint=np.c_[core, pooled], fakejoint=np.c_[motion, exposure(wrong), pooled]
        )
        if audit is not None:
            return audit(b, d, src, n, a, i, j, live, motion, pooled)
        rows = []
        index = dict(zip(n["r"], src, strict=True))
        for key, tr, te in folds(b, np.array([index[rid] for rid in r])):
            tag = key[:-1]
            assert not tr[te, np.arange(len(i))].any()
            w = tr.astype("f") / np.bincount(r)[r].astype("f")
            vals = {}
            for name, design in models.items():
                vals[name] = np.stack([(fit(design, y, w, te) - y) ** 2 for y in targets.values()], 1)
            for scope, take in dict(all=i >= 0, alternate=wrong != g, blocked=~ray["wall0"][i, j, g]).items():
                if tag == "strict":
                    print(scope, take.sum(), [int(y[take].sum()) for y in targets.values()])
                compare(
                    rows,
                    d,
                    r,
                    take,
                    0,
                    scope,
                    tag,
                    vals,
                    [
                        ("pool", "motion"),
                        ("joint", "pool"),
                        ("joint", "fakejoint"),
                        ("motion", "base"),
                        ("source", "motion"),
                        ("source", "wrong"),
                        ("history", "source"),
                    ],
                    list(targets),
                )
            print(tag, flush=True)
        pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixrescue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
