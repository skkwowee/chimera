"""Mimetite. Forecast gun damage to the original shooter within 16 ticks from a previously quiet rival.
Spectator only. Require no rival firearm report for the last 32 ticks
including the query and its left endpoint. Use a hierarchy of empirical
frequencies, comparing rival alignment on the shooter and on any target.
"""

import numpy as np
import pandas as pd
from adamitefire16 import FILE, RAYS, align, development, features, g, k, m, read, rival, rotate
from adamitesight16 import learn
from johannseniteaudit16 import slot
from johannsenitenet16 import forward
from seranditescore16 import e


def cues(z, r):
    with np.load(RAYS) as f:
        ix = align(f, z)
        pose = f["pose"][ix]
        rays = f["rays"][ix]
    i = np.arange(len(r))
    p, v = k.position(pose[:, None], 0)

    def evidence(q, h=0):
        delta = p - p[i, q, None]
        delta[:, :, 2] -= 16
        dist = np.linalg.norm(delta, axis=2).clip(1)
        ang = np.degrees(np.arccos(((v[i, q, None] * delta).sum(2) / dist).clip(-1, 1)))
        line = rays[i, q, :, h]
        valid = z["live"] & (np.arange(10) // 5 != q[:, None] // 5)
        strength = 5 - np.searchsorted([2, 5, 10, 20, 45], ang)
        return np.where(valid & line[:, :, 1] & line[:, :, 2], 1 + strength, 0)

    hit = evidence(r)
    peer = rotate(z["live"])[i, r]
    u = z["u"]
    own = hit[i, u]
    alt = np.where(np.arange(10) != u[:, None], hit, 0).max(1)
    return dict(
        own=own,
        any=hit.max(1),
        wrong=evidence(peer)[i, u],
        split=7 * own + alt,
        move=7 * own + evidence(r, 1)[i, u],
        reverse=7 * own + evidence(r, 3)[i, u],
        mutual=7 * own + evidence(u)[i, r],
        flash=2 * own + (pose[i, r, 14] > 0),
    )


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
    stamp = (100 * z["r"].astype(np.int64)[:, None] + 10 * r[:, None] + np.arange(10)) * 10**7 + z["t"][:, None]
    lag = forward(k.events(), stamp[quiet], "pair")
    u = z["u"][quiet]
    hit = lag[np.arange(len(u)), u]
    other = np.where((np.arange(10) != u[:, None]) & z["live"][quiet], lag, 999).min(1)
    dead = z["die"][quiet][np.arange(len(u)), r[quiet]]
    y = hit <= 16
    print(len(y), y.sum(), (other <= 16).sum())
    b = {a: z[a][quiet] for a in ("r", "t", "u")}
    meta = d.iloc[b["r"]].reset_index(drop=True)
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        pred = dict(base=learn(y, cv, [coarse, fine]))
        for name, s in signals.items():
            x = s[quiet].astype(int)
            n = x.max() + 1
            levels = [x, n * coarse + x, n * fine + x]
            if n > 7:
                levels.insert(0, signals["own"][quiet])
            pred[name] = learn(y, cv, levels)
        for a in ("base", "any", "wrong", "split", "move", "reverse", "mutual", "flash"):
            g.summarize(
                rows,
                meta,
                "brier",
                split,
                "quiet",
                a + "_vs_own",
                ["damage16"],
                ((pred[a] - y) ** 2)[:, None],
                ((pred["own"] - y) ** 2)[:, None],
            )
        for name, p in pred.items():
            for cut in (0, 0.15, 0.25, 0.3, 0.4):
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
                        other=(other[i] <= 16).sum(),
                        died=(dead[i] <= 64).sum(),
                        median_s=np.median(hit[good]) / 64 if len(good) else np.nan,
                    )
                )
                if split == "strict" and name == "own" and cut == 0.25:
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
                            hit[ix],
                            other[ix],
                            dead[ix],
                        )
    pd.DataFrame(rows).to_csv(m.OUT / "mimetitedirect.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
