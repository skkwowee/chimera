"""Forecast a new line of fire from a teammate outside the current contact. Development only."""

import numpy as np
import pandas as pd
from gapliveview16 import flash_estimate
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldemission16 import signals
from worldinertia16 import OFF, hits
from worldproject16 import project
from worldrotategate16 import main as run
from worldturngate16 import read


def main(moment=None):
    rows = []
    calls = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        t = core()
        n = len(r)
        mid = read(d, t, 1)
        future = read(d, t, 3)
        proj = project(d, r, old, now, future, u, s, v, separate=True)
        np.testing.assert_array_equal(proj[:, 0], wall[:, 2])

        def fog(x, k):
            eye = x[:, :, :3].copy()
            eye[:, :, 2] += 64 - 18 * x[:, :, 11]
            body = x[:, :, :3].copy()
            body[:, :, 2] += 45 - 14 * x[:, :, 11]
            return obscured(
                clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + k / 64)), u, eye[u, s], body[u, v]
            )

        def angle(x, ang):
            gap = x[u, v, :3] - x[u, s, :3]
            gap[:, 2] += -19 - 14 * x[u, v, 11] + 18 * x[u, s, 11]
            yaw, pitch = np.deg2rad(ang[u, s]).T
            view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            return np.rad2deg(np.arccos(((gap * view).sum(1) / np.linalg.norm(gap, axis=1).clip(1)).clip(-1, 1)))

        visible = ready & wall[:, 2] & ~fog(now, 16)
        close = visible & (aim >= np.exp(-1))
        hurt = hits(d, r, t, u, s, v) > 0
        cue, _ = signals(d, t, r)
        # Observer s is not already in the focal duel. Opponent v threatens another teammate.
        threat = close[rev] | hurt[rev]
        hot = np.bincount(10 * u + v, threat, minlength=10 * n)[10 * u + v] > 0
        eligible = hot & ~threat & ~close & ~hurt
        a = np.flatnonzero(eligible)
        h = u[a]

        def count(z):
            return np.bincount(h, z, minlength=n)

        raw = np.concatenate(
            [t["x"][:, :, :, 14], np.stack([mid[:, :, 14], now[:, :, 14], future[:, :, 14]], 1)], axis=1
        )
        valid = flash_estimate(raw, -np.r_[OFF, 8, 16, 32])[:, -1] < 0.1
        target = (
            proj[:, 4]
            & ~fog(future, 32)
            & valid[u, s]
            & (future[u, s, 5] > 0)
            & (future[u, v, 5] > 0)
            & (angle(future, future[:, :, 3:5]) <= 15)
        )[a]
        first_hit = np.full((n, 10, 10), 999)
        onset = np.full((n, 10), 999)
        late = np.zeros((n, 10, 10), bool)
        keys = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
        with np.load(OUT / "popfire-local.npz") as f:
            log = f["events"]
        for k, key in enumerate(keys):
            lo, hi = np.searchsorted(log[:, 0], [key, key + 1])
            _, stamp, src, dst, gun, kind, dmg = log[lo:hi].T
            delta = stamp - t["tick"][k]
            ok = (delta > 32) & (delta <= 128) & (kind == 0) & (dmg > 0) & (gun == 1) & (src >= 0) & (dst >= 0)
            np.minimum.at(first_hit[k], (src[ok], dst[ok]), delta[ok])
            prior = (
                (delta > -64)
                & (delta <= 16)
                & (kind == 0)
                & (dmg > 0)
                & (gun == 1)
                & (src >= 0)
                & (dst >= 0)
                & (src // 5 != dst // 5)
            )
            np.minimum.at(onset[k], src[prior], delta[prior])
            late[k, src[ok], dst[ok]] = True
        hit = late[h, s[a], v[a]]
        near = np.exp(-np.linalg.norm(now[u, s, :3] - now[u, v, :3], axis=1) / 600)
        base = np.c_[
            np.ones(len(u)),
            near,
            aim,
            aim[rev],
            visible,
            visible[rev],
            wall[:, 2],
            ready,
            visible * aim,
            now[u, s, 5] / 100,
            now[u, v, 5] / 100,
        ]
        audio = np.c_[cue[u, s], cue[u, v], cue[u, v] * near[:, None]]

        def delta(x, y):
            return (x - y + 180) % 360 - 180

        end = now[:, :, 3:5]
        projected = end + 2 * delta(end, mid[:, :, 3:5])
        projected[:, :, 1] = projected[:, :, 1].clip(-89, 89)
        turn = np.exp(-angle(now, projected) / 15)
        inertia = np.c_[turn, turn * visible, np.exp(-angle(now, mid[:, :, 3:5]) / 15)]

        def motion(k):
            return np.c_[proj[:, k], proj[:, k] * aim, proj[:, k] * turn]

        static = np.c_[base, audio]
        design = {
            "base": base,
            "static": static,
            "inertia": np.c_[static, inertia],
            "full": np.c_[static, inertia, motion(1)],
            "back": np.c_[static, inertia, motion(2)],
            "peer": np.c_[static, inertia, motion(3)],
            "muted": np.c_[base, inertia, motion(1)],
        }
        for name, k in [("observer", 5), ("opponent", 6)]:
            design[name] = np.c_[static, inertia, motion(k)]
            design[name + "_muted"] = np.c_[base, inertia, motion(k)]
        design["muted_static"] = np.c_[base, inertia]

        if moment is not None:
            return moment(
                d,
                r,
                t,
                old,
                mid,
                now,
                h,
                s[a],
                v[a],
                aim[a],
                turn[a],
                target,
                first_hit[h, s[a], v[a]],
                onset[h, v[a]],
                design["muted_static"][a],
                design["observer_muted"][a],
            )

        def score(split, meta, g, use, w, fold, *args):
            mask = use & (count(np.ones(len(a))) > 0)
            losses = {}
            for name, z in design.items():
                x = z[a]

                def train(label, subset, x=x):
                    idx = np.flatnonzero(subset)
                    beta = fit(x[idx], label[idx], np.arange(len(idx)), w[:, h[idx]], True, pen=32)
                    return expit((x * beta[fold[h]]).sum(1))

                allrows = np.ones(len(h), bool)
                risk = train(target, allrows)
                direct = train(hit, allrows)
                mix = risk * train(hit, target) + (1 - risk) * train(hit, ~target)
                losses[name] = np.c_[count((risk - target) ** 2), count((direct - hit) ** 2), count((mix - hit) ** 2)]
                peak = np.zeros(n)
                np.maximum.at(peak, h, risk)
                pick = np.full(n, len(a))
                np.minimum.at(pick, h, np.where(peak[h] == risk, np.arange(len(a)), len(a)))
                for cutoff in [0.1, 0.2, 0.35]:
                    flag = mask & (peak >= cutoff)
                    pos = pick[flag]
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=use.sum(),
                            eligible=mask.sum(),
                            events=(mask & (count(target) > 0)).sum(),
                            pairs=use[h].sum(),
                            new=(target & use[h]).sum(),
                            follow=(target & hit & use[h]).sum(),
                            damage=(hit & use[h]).sum(),
                            calls=len(pos),
                            hits=target[pos].sum(),
                            errors=(~target[pos]).sum(),
                            expected=peak[flag].sum(),
                            both=(target[pos] & hit[pos]).sum(),
                        )
                    )
            tests = [("full", k) for k in design if k != "full"] + [
                ("muted", k) for k in ["observer_muted", "opponent_muted", "muted_static"]
            ]
            compare(rows, meta, g, mask, 16, "response", split, losses, tests, ["new", "direct", "mix"])
            compare(
                rows,
                meta,
                g,
                mask,
                16,
                "damage",
                split,
                {"mix": losses["full"][:, 2:], "direct": losses["full"][:, 1:2]},
                [("mix", "direct")],
                ["damage"],
            )
            print(split, mask.sum(), flush=True)

        return score

    run(chain=chain)
    if moment is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldfill16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldfill16_calls.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
