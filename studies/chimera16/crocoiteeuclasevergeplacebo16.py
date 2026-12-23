"""Do toward-cue turns exceed pre-cue movement on the same observer and two rivals?"""

import numpy as np
import pandas as pd
from crocoiteeuclasequilldata16 import degrees, events
from crocoiteeuclasereedscore16 import baseline, old, score, units
from crocoiteeuclasevergememory16 import follow, load, store
from crocoiteeuclasevergenet16 import OUT, path


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(store("memory")) as f:
        cue = f["32_logged"]
    with np.load(old("gradient")) as g:
        _, risk = baseline(g["strict"] * 1.025, 32)
    start, mid, end = (z["x"][s, n] for n in (4, 6, 8))
    before = follow(mid, mid, start[:, :, 3:5])
    now = follow(mid, mid, mid[:, :, 3:5])
    after = follow(mid, mid, end[:, :, 3:5])
    pos = mid[:, :, :3]
    dist = np.linalg.norm(pos[:, :, None] - pos[:, None, :], axis=3)
    angle = degrees(mid)
    shooter = a["killer"][:, None] == np.arange(10)
    ray = z["view"][s]
    hidden = ~ray[:, 3:7].any(1)
    valid = cue[:, :, :, 0] & hidden & (a["ok"] & a["32_valid"])[:, None, None]
    valid &= ~shooter[:, None, :] & ~shooter[:, :, None] & (dist < 2000) & (angle < 125)
    counts = events(dict(r=z["r"][s], t=z["t"][s]))
    prior = (counts("shot", -16, 0) > 0) | (counts("give", -16, 0) > 0)
    for idx, name in ((2, "ally"), (3, "shot"), (4, "step")):
        keep = valid.copy()
        if idx >= 3:
            keep &= ~cue[:, :, :, 2]
        if idx == 4:
            keep &= ~(cue[:, :, :, 3] | cue[:, :, :, 5])
        u, i, j = np.where(keep & cue[:, :, :, idx])
        da = np.abs(angle[u, i] - angle[u, i, j, None])
        gap = np.abs(dist[u, i] - dist[u, i, j, None])
        delta = np.abs(risk[u] - risk[u, j, None])

        def measure(k, u=u, i=i):
            pair = u, i, k
            pre = now[pair] - before[pair]
            post = after[pair] - now[pair]
            return np.c_[
                dist[pair],
                angle[pair],
                pre,
                post,
                post - pre,
                post > 0.1,
                risk[u, k],
                a["y"][u, k],
                a["y"][u, k] - risk[u, k],
            ]

        for design in ("original", "risk"):
            ok = keep[u, i] & ~cue[u, i, :, idx] & (da < 20) & (gap < 400)
            if design == "risk":
                ok &= delta < 0.04
            w = np.where(ok, da + gap / 20 + delta * (250 if design == "risk" else 0), np.inf).argmin(1)
            take = ok.any(1)
            no_prior = take & ~prior[u, j] & ~prior[u, w]
            strict = take & (da[np.arange(len(w)), w] < 10) & (gap[np.arange(len(w)), w] < 200)
            groups = units(dict(r=ids), r[u], dict(all=take, onset=no_prior, close=strict))
            score(
                rows,
                d,
                groups,
                design,
                name,
                dict(cue=measure(j), other=measure(w)),
                ["dist", "angle", "pre", "post", "delta", "turn", "risk", "victim", "residual"],
                "other",
            )
            print(name, design, take.sum())
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasevergeplacebo.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
