"""Competing incoming gun damage paths after a teammate is wounded. Development only."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixrescue16 import OUT, compare, fit, folds, main, store
from crocoiteeuclaseloomlabel16 import events


def prepare(b, d, src, n, a, i, j, live, motion, pooled):
    r = a["r"][i]
    t = a["tick"][i]
    g = a["g"][i]
    v = a["v"][i]
    rr, tt, k, l, gun, kind, damage = events()

    def next_event(source, target, kill=False):
        mask = (k >= 0) & (k < 10) & (l >= 0) & (l < 10) & (k // 5 != l // 5) & (gun == 1)
        mask &= (kind == 1) if kill else ((kind == 0) & (damage > 0))
        key = np.sort((rr[mask] * 100 + k[mask] * 10 + l[mask]) * 10**7 + tt[mask])
        start = (r * 100 + source * 10 + target) * 10**7 + t
        return np.minimum(9999, np.r_[key, 10**17][np.searchsorted(key, start, "right")] - start)

    h = np.arange(len(i))
    slots = np.arange(10)
    valid = live & (slots // 5 != j[:, None] // 5)
    times = np.stack([next_event(slot, j) for slot in slots], 1)
    direct = times[h, g]
    other = np.where(valid & (slots != g[:, None]), times, 9999).min(1)
    hit = np.minimum(direct, other) <= 128
    same = hit & (direct < other)
    different = hit & (other < direct)
    kill = next_event(g, v, True)
    counter = next_event(j, g, True)
    trade = (kill < counter) & (counter <= 128)
    assert (valid[h, g]).all()
    assert not np.any(hit & (direct == other))
    assert np.array_equal(hit, times.min(1) <= 128)
    targets = dict(hit=hit, shooter=same, other=different, death=a["lost"][i, j] <= 128, trade=trade)
    with np.load(store("ray")) as ray:
        clear = ray["wall0"][i, j] & ~ray["smoke0"][i, j]
        angle = ray["angle0"][i]
    pos = a["pose"][i, -1, :, 2:5]
    near = np.exp(-np.linalg.norm(pos - pos[h, j, None], axis=2) / 800)
    back = np.exp(-angle[h, :, j] / 10)
    state = np.c_[motion, pooled, (valid * near * clear).max(1)]

    def split(source):
        feats = np.stack([near, clear, near * clear, clear * back], 2)
        rest = valid & (slots != source[:, None])
        return np.c_[state, feats[h, source], (rest[:, :, None] * feats).max(1)]

    alt = g.copy()
    for delta in range(4, 0, -1):
        slot = (g + delta) % 5 + g // 5 * 5
        alt = np.where(valid[h, slot], slot, alt)
    count = valid.sum(1)
    designs = dict(
        state=state,
        split=split(g),
        wrong=split(alt),
        count=np.c_[state, count, count > 1],
        adjusted=np.c_[split(g), count, count > 1],
    )
    earliest = np.full(r.max() + 1, 10**9)
    np.minimum.at(earliest, r, t)
    index = dict(zip(n["r"], src, strict=True))
    return r, t, g, valid, targets, designs, earliest, index


def audit(b, d, src, n, a, i, j, live, motion, pooled):
    r, t, g, valid, targets, designs, earliest, index = prepare(b, d, src, n, a, i, j, live, motion, pooled)
    h = np.arange(len(i))
    hit = targets["hit"]
    rows = []
    for key, tr, te in folds(b, np.array([index[rid] for rid in r])):
        assert not tr[te, h].any()
        w = tr.astype("f") / np.bincount(r)[r].astype("f")
        vals = {}
        for tag, x in designs.items():
            p = {name: fit(x, y, w, te) for name, y in targets.items()}
            summed = (p["shooter"] + p["other"]).clip(0, 1)
            vals[tag] = np.stack([(p[name] - y) ** 2 for name, y in targets.items()] + [(summed - hit) ** 2], 1)
            vals[tag + "sum"] = ((summed - hit) ** 2)[:, None]
            vals[tag + "direct"] = ((p["hit"] - hit) ** 2)[:, None]
        for scope, take in dict(all=i >= 0, first=t == earliest[r], alternate=valid.sum(1) > 1).items():
            if key == "strict_":
                print(scope, take.sum(), [int(y[take].sum()) for y in targets.values()])
            compare(
                rows,
                d,
                r,
                take,
                0,
                scope,
                key[:-1],
                vals,
                [("split", "state"), ("split", "wrong"), ("adjusted", "count")],
                list(targets) + ["sum"],
            )
            compare(
                rows,
                d,
                r,
                take,
                0,
                scope,
                key[:-1],
                vals,
                [("splitsum", "splitdirect"), ("splitsum", "statedirect")],
                ["hit"],
            )
        print(key, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixcross.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(audit)
