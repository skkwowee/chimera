"""Does cue identity predict an aim change toward a fixed bearing? Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldinertia16 import hits
from worldrotategate16 import main as run
from worldturngate16 import read


def main(sectors=None):
    rows = []
    calls = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        t = core()
        mid = read(d, t, 1)
        future = read(d, t, 3)
        eye = now[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * now[:, :, 11]
        body = now[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * now[:, :, 11]
        smoke = clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.25))
        visible = wall[:, 2] & ready & ~obscured(smoke, u, eye[u, s], body[u, v])
        gap = body[u, v] - eye[u, s]
        distance = np.linalg.norm(gap, axis=1).clip(1)

        def angle(z):
            yaw, pitch = np.deg2rad(z[u, s]).T
            direction = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            return np.rad2deg(np.arccos(((gap * direction).sum(1) / distance).clip(-1, 1)))

        end = now[:, :, 3:5]
        past = mid[:, :, 3:5]
        extrap = end + 2 * ((end - past + 180) % 360 - 180)
        extrap[:, :, 1] = extrap[:, :, 1].clip(-89, 89)
        start = angle(end)
        finish = angle(future[:, :, 3:5])
        a = np.flatnonzero((start >= 20) & (start <= 100))
        h = u[a]
        target = ((finish <= 15) & (start - finish >= 10) & (future[u, s, 5] > 0))[a]
        key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
        with np.load(OUT / "popfire-local.npz") as f:
            log = f["events"]
        flags = np.zeros((n, 10, 4), bool)
        later = np.full((n, 10, 10), 999)
        for l, k in enumerate(key):
            lo, hi = np.searchsorted(log[:, 0], [k, k + 1])
            _, stamp, src, dst, gun, kind, dmg = log[lo:hi].T
            delta = stamp - t["tick"][l]
            ok = (src >= 0) & (delta > 0) & (delta <= 16)
            for c, signal in enumerate([(kind == 2) & (gun == 1), kind == 3]):
                for q in range(2):
                    flags[l, src[ok & signal & ((delta > 8) == q)], 2 * c + q] = True
            hit = (src >= 0) & (dst >= 0) & (delta > 32) & (delta <= 128) & (kind == 0) & (gun == 1) & (dmg > 0)
            np.minimum.at(later[l], (src[hit], dst[hit]), delta[hit])
        damage = hits(d, r, t, u, s, v) > 0
        personal = damage[rev]
        ally = np.bincount(10 * u + v, personal, minlength=n * 10)[10 * u + v] > personal.astype(int)
        cues = np.c_[flags[u, v], personal, ally]
        peer = rotate(old[:, :, 5] > 0)
        table = np.full((n, 10, 10), -1)
        table[u, s, v] = np.arange(len(u))
        wrong = table[u, s, peer[u, v]]
        assert (wrong >= 0).all()
        near = np.exp(-distance / 850)
        align = np.exp(-angle(extrap) / 15)
        geometry = np.c_[
            np.ones(len(u)),
            near,
            aim,
            aim[rev],
            visible,
            visible[rev],
            wall[:, 2],
            ready,
            now[u, s, 5] / 100,
            now[u, v, 5] / 100,
            damage,
            flags[u, s],
            np.linalg.norm(now[u, s, :3] - old[u, s, :3], axis=1) / 70,
        ]
        base = np.c_[geometry, align, align * visible, np.exp(-angle(past) / 15), np.exp(-angle(old[:, :, 3:5]) / 15)]

        def add(z):
            return np.c_[z, z * near[:, None]]

        design = {
            "base": base,
            "full": np.c_[base, add(cues)],
            "peer": np.c_[base, add(cues[wrong])],
            "nohit": np.c_[base, add(cues[:, :4])],
            "nosound": np.c_[base, add(cues[:, 4:])],
            "nostep": np.c_[base, add(cues[:, [0, 1, 4, 5]])],
            "pooled": np.c_[base, add(np.c_[cues[:, :4].reshape(len(u), 2, 2).any(2), cues[:, 4:]])],
            "still": geometry,
        }
        stamp = later[h, s[a], v[a]]
        hit = stamp <= 128
        if sectors is not None:
            return sectors(
                n, h, s[a], gap[a] / distance[a, None], finish[a], target, stamp, {k: z[a] for k, z in design.items()}
            )

        def count(z):
            return np.bincount(h, z, minlength=n)

        def score(split, meta, g, use, w, fold, *args):
            losses = {}
            quiet = ~(personal | damage)[a] & ~visible[a] & ~flags[h, s[a], :2].any(1)
            masks = {
                "all": np.ones(len(h), bool),
                "outside": quiet,
                "self": personal[a],
                "ally": ally[a] & ~personal[a],
            }
            for name, z in design.items():
                x = z[a]
                co = np.vstack(
                    [fit(x, target, np.arange(len(h)), w[k : k + 4, h], True, pen=32) for k in range(0, len(w), 4)]
                )
                risk = expit((x * co[fold[h]]).sum(1))
                losses[name] = np.column_stack([count(mask * (risk - target) ** 2) for mask in masks.values()])
                for group, mask in masks.items():
                    ok = use[h] & mask
                    peak = np.zeros(n)
                    np.maximum.at(peak, h, risk * ok)
                    pick = np.full(n, len(h))
                    np.minimum.at(pick, h, np.where(ok & (peak[h] == risk), np.arange(len(h)), len(h)))
                    for cutoff in [0.05, 0.1, 0.2]:
                        idx = pick[peak >= cutoff]
                        good = idx[target[idx]]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                group=group,
                                threshold=cutoff,
                                reads=(count(ok) > 0).sum(),
                                pairs=ok.sum(),
                                events=(target & ok).sum(),
                                event_reads=(count(target & ok) > 0).sum(),
                                follow=(target & hit & ok).sum(),
                                damage=(hit & ok).sum(),
                                calls=len(idx),
                                hits=len(good),
                                errors=len(idx) - len(good),
                                expected=risk[idx].sum(),
                                both=hit[good].sum(),
                            )
                        )
            tests = [("full", k) for k in design if k != "full"] + [("base", "still")]
            for col, (name, mask) in enumerate(masks.items()):
                test = use & (count(mask) > 0)
                print(split, name, test.sum(), flush=True)
                if test.sum() > 0:
                    compare(
                        rows,
                        meta,
                        g,
                        test,
                        16,
                        name,
                        split,
                        {k: v[:, [col]] for k, v in losses.items()},
                        tests,
                        ["turn"],
                    )

        return score

    run(chain=chain)
    if sectors is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldorient16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldorient16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
