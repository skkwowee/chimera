"""Adamite. Forecast fresh gunfire from a previously quiet rival.
Spectator only. Require no rival firearm report for the last 32 ticks
including the query and its left endpoint. Use a hierarchy of empirical
frequencies, comparing rival alignment on the shooter and on any target.
"""

import numpy as np
import pandas as pd
from adamitefire16 import FILE, RAYS, align, development, features, g, k, m, read, rival, rotate
from johannseniteaudit16 import slot
from seranditescore16 import e


def cues(z, r):
    with np.load(RAYS) as f:
        ix = align(f, z)
        pose = f["pose"][ix]
        rays = f["rays"][ix]
    i = np.arange(len(r))
    p, v = k.position(pose[:, None], 0)

    def evidence(q):
        delta = p - p[i, q, None]
        delta[:, :, 2] -= 16
        dist = np.linalg.norm(delta, axis=2).clip(1)
        ang = np.degrees(np.arccos(((v[i, q, None] * delta).sum(2) / dist).clip(-1, 1)))
        line = rays[i, q, :, 0]
        valid = z["live"] & (np.arange(10) // 5 != q[:, None] // 5)
        strength = 5 - np.searchsorted([2, 5, 10, 20, 45], ang)
        return np.where(valid & line[:, :, 1] & line[:, :, 2], 1 + strength, 0)

    hit = evidence(r)
    peer = rotate(z["live"])[i, r]
    return dict(own=hit[i, z["u"]], any=hit.max(1), wrong=evidence(peer).max(1))


def learn(y, cv, levels):
    p = np.zeros(len(y))
    for tr, te in zip(*cv, strict=True):
        v = y[tr].mean()
        for x in levels:
            n = np.bincount(x[tr], minlength=x.max() + 1)
            h = np.bincount(x[tr], weights=y[tr], minlength=len(n))
            v = (h[x[te]] + 24 * v) / (n[x[te]] + 24)
        p[te] = v
    return p


def main():
    z, _, _ = read(FILE)
    d = development()[0]
    r = rival(z)
    shot, designs = features(z, np.c_[z["u"], r])
    clock = (100 * z["r"] + r) * 10**7 + z["t"]
    reports = k.events()["shot"]
    quiet = np.searchsorted(reports, clock, side="right") == np.searchsorted(reports, clock - 32)
    assert quiet.sum() == 42593
    signals = cues(z, r)
    coarse, fine = [x[quiet, 1] for x in designs["burst"]]
    y = shot[quiet, 1] <= 8
    b = {a: z[a][quiet] for a in ("r", "t", "u")}
    meta = d.iloc[b["r"]].reset_index(drop=True)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        pred = dict(base=learn(y, cv, [coarse, fine]))
        for name, s in signals.items():
            x = s[quiet].astype(int)
            pred[name] = learn(y, cv, [x, 7 * coarse + x, 7 * fine + x])
        for a in ("base", "own", "wrong"):
            g.summarize(
                rows,
                meta,
                "brier",
                split,
                "quiet",
                a + "_vs_any",
                ["shot8"],
                ((pred[a] - y) ** 2)[:, None],
                ((pred["any"] - y) ** 2)[:, None],
            )
        for name, p in pred.items():
            for cut in (0, 0.15, 0.25, 0.4, 0.5):
                i = e.first_crossing(b, p, cut)
                if not len(i):
                    continue
                good = i[y[i]]
                rows.append(
                    dict(
                        panel="alerts",
                        split=split,
                        design=name,
                        cut=cut,
                        n=len(i),
                        hits=len(good),
                        forecast=p[i].mean(),
                        rate=y[i].mean(),
                        median_s=np.median(shot[quiet, 1][good]) / 64 if len(good) else np.nan,
                    )
                )
                if split == "strict" and name == "any" and cut == 0.25:
                    for ix in list(good[:2]) + list(i[~y[i]][:2]):
                        rec = meta.iloc[ix]
                        print(
                            rec["pair"],
                            rec["map"],
                            rec["round"],
                            b["t"][ix],
                            slot(b["u"][ix]),
                            slot(r[quiet][ix]),
                            p[ix],
                            shot[quiet, 1][ix],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "adamitesight.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
