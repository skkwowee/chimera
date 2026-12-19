"""Development staggered orientation among listeners to the same hidden step.

B and nearest eligible teammate A both have blocked in-radius pulse pairs
and survive to cutoff with step source. Compare first gunfire after silence
(-32..0) in ticks 1..8 or 26..32 vs none through +32. Rotate A to the
next live non-B teammate at onset as a sensitivity. Target is always fixed
step bearing from B. Post minus early compares 16..32 vs 0..16 yaw gains,
not a pre-exposure baseline. Late firing overlaps the final interval.
Rows are listener-step pairs. Hearing, targets and intent are unobserved.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    core = np.load(OUT / "pulsefeatures-local.npz")["core"]
    r, e = np.where(core[..., 2] > 0)
    b = e // 5
    j = (1 - b // 5) * 5 + e % 5
    slots = np.arange(10)
    candidates = (
        (slots // 5 == b[:, None] // 5) & (slots != b[:, None]) & (core[r[:, None], slots * 5 + j[:, None] % 5, 2] > 0)
    )
    keep = candidates.any(1)
    r, e, b, j, candidates = [v[keep] for v in [r, e, b, j, candidates]]
    row = np.arange(len(r))
    pos = np.empty((len(r), 10, 4))
    yaw = np.empty((len(r), 4))
    step = np.empty((len(r), 3))
    for (series, demo), ix in d.groupby(["series", "demo"]).indices.items():
        u = np.flatnonzero(np.isin(r, ix))
        q = np.searchsorted(ix, r[u])
        with np.load(OUT / "pulse_local" / f"{series}_{demo}.npz") as z:
            p = z["pose"]
            pos[u] = p[q, j[u], 1, :, :4]
            yaw[u] = p[q, j[u], :, b[u], 4]
            onset = z["onset"][q, j[u]]
            np.testing.assert_array_equal(onset[:, 0], core[r[u], e[u], 4] * 128)
            step[u] = onset[:, 2:]
    origin = pos[row, b, 1:]
    offset = step - origin
    bearing = np.degrees(np.arctan2(offset[:, 1], offset[:, 0]))
    err = abs((yaw - bearing[:, None] + 180) % 360 - 180)
    np.testing.assert_allclose(np.cos(np.radians(err[:, 1])), core[r, e, 5], atol=1e-5)
    prior, early, late = -np.diff(err, axis=1).T
    gap = np.linalg.norm(pos[:, :, 1:] - origin[:, None], axis=2)
    a = np.where(candidates, gap, np.inf).argmin(1)
    alt = (slots // 5 == b[:, None] // 5) & (slots != b[:, None]) & (slots != a[:, None]) & (pos[:, :, 0] > 0)
    rotated = np.where(alt, (slots - a[:, None]) % 5, 99).argmin(1)
    c = np.load(OUT / "pulsefine-local.npy", mmap_mode="r")[r, j]
    distance = np.linalg.norm(offset, axis=1)
    strata = pd.factorize(
        pd.MultiIndex.from_arrays([b // 5, err[:, 1] // 30, np.round(prior / 15), distance // 400, gap[row, a] // 600])
    )[0]
    values = pd.DataFrame(
        dict(
            error=err[:, 1],
            prior=prior,
            early=early,
            late=late,
            change=late - early,
            early_turn=early >= 10,
            late_turn=late >= 10,
        )
    )
    rows = []
    for who, slot, base in [
        ("nearest", a, r >= 0),
        ("rotatable", a, alt.any(1)),
        ("rotated", rotated, alt.any(1)),
        ("quiet", a, ~c[row, b].any(1) & ~c[row, j].any(1)),
    ]:
        shots = c[row, slot]
        ok = base & ~shots[:, :5].any(1)
        silent = ok & ~shots.any(1)
        for timing, exposed in [
            ("early", ok & shots[:, 5:7].any(1)),
            ("late", ok & ~shots[:, 5:8].any(1) & (shots[:, 8] > 0)),
        ]:
            for split, k in [("pooled", r >= 0), ("scored", r < n), ("extra", r >= n)]:
                f = k & exposed
                s = k & silent
                left = np.bincount(strata, weights=f)[strata]
                right = np.bincount(strata, weights=s)[strata]
                for arm, w in [
                    ("raw_fire", f),
                    ("matched_fire", f & (right > 0)),
                    ("matched_silent", s * left / right.clip(min=1)),
                ]:
                    if not w.sum():
                        continue
                    rows.append(
                        dict(
                            source=who,
                            timing=timing,
                            split=split,
                            arm=arm,
                            pairs=(w > 0).sum(),
                            events=np.unique((10 * r + j)[w > 0]).size,
                            **dict(zip(values.columns, np.average(values, axis=0, weights=w), strict=True)),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stepchain.csv", index=False, float_format="%.6f")
    print(
        df[((df.source == "nearest") | ((df.split == "pooled") & (df.timing == "early"))) & (df.arm != "raw_fire")]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
