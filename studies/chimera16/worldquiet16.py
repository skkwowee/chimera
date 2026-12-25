"""Forecast new gunfire after a second of silence. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldemission16 import signals
from worldproject16 import project
from worldrotategate16 import main as run
from worldturngate16 import read


def main(study=None):
    rows = []
    alerts = []
    ranks = []

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        # Reuse current pose in the optional future diagnostic slot. No future poses read.
        rays = project(d, r, old, now, now, u, s, v)
        np.testing.assert_array_equal(rays[:, 0], wall[:, 2])
        t = core()
        cue, _ = signals(d, t, r)
        eye = now[:, :, :3].copy()
        eye[:, :, 2] += 64 - 18 * now[:, :, 11]
        body = now[:, :, :3].copy()
        body[:, :, 2] += 45 - 14 * now[:, :, 11]
        smoke = clouds(d.iloc[r].reset_index(drop=True).assign(seconds=t["clock"] + 0.25))
        fog = obscured(smoke, u, eye[u, s], body[u, v])
        active = ready & ~fog
        access = active & wall[:, 2]
        projected = active & rays[:, 1]
        shot, step = cue[u, s].T
        live = old[:, :, 5] > 0
        peer = rotate(live)
        h, k = np.where(live)

        def peak(z):
            out = np.zeros((n, 10))
            np.maximum.at(out, (u, s), z)
            return out[h, k]

        def count(z):
            return np.bincount(u * 10 + s, z, minlength=n * 10).reshape(n, 10)[h, k]

        keys = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
        with np.load(OUT / "popfire-local.npz") as f:
            events = f["events"]
        last = np.full((n, 10), 999)
        next_fire = last.copy()
        burst = np.zeros((n, 10))
        for q, key in enumerate(keys):
            lo, hi = np.searchsorted(events[:, 0], [key, key + 1])
            _, stamp, src, _, gun, kind, _ = events[lo:hi].T
            dt0 = stamp - t["tick"][q] - 16
            legal = (src >= 0) & (gun == 1) & (kind == 2)
            prev = legal & (dt0 <= 0) & (dt0 > -64)
            future = legal & (dt0 > 0) & (dt0 <= 48)
            np.minimum.at(last[q], src[prev], -dt0[prev])
            np.minimum.at(next_fire[q], src[future], dt0[future])
            np.add.at(burst[q], src[prev & (dt0 > -16)], 1)
        np.testing.assert_array_equal(burst > 0, cue[:, :, 0])
        later = next_fire[h, k]

        base = np.c_[
            np.ones(len(h)),
            k < 5,
            now[h, k, 5] / 100,
            now[h, k, 6] / 100,
            now[h, k, 8] > 0,
            now[h, k, 9],
            now[h, k, 11],
            now[h, k, 14].clip(0, 1),
            cue[h, k],
            np.linalg.norm(now[h, k, :3] - old[h, k, :3], axis=1) / 60,
        ]
        focus = np.c_[
            peak(access * aim),
            peak(projected * aim),
            peak(aim),
            count(access),
            count(projected),
            peak((access * aim)[rev]),
            peak(aim * shot[rev]),
            peak(aim * step[rev]),
        ]
        ammo = now[h, k, 8]
        weapon = np.c_[
            ammo.clip(0, 40) / 30,
            (ammo > 0) & (ammo <= 3),
            now[h, k, 10],
            old[h, k, 19],
            old[h, k, 9] != now[h, k, 9],
            (old[h, k, 8] - ammo).clip(-5, 5) / 5,
        ]
        recent = last[h, k]
        timing = np.c_[
            recent <= 3, recent <= 8, recent <= 32, burst[h, k], np.exp(-recent / 16), old[h, k, 19] * (recent <= 48)
        ]
        idx = np.full(live.shape, -1)
        idx[h, k] = np.arange(len(h))
        alt = idx[h, peer[h, k]]
        assert (alt >= 0).all()
        quiet = recent >= 64
        mid = read(d, t, 1)

        def alignment(frame):
            gap = frame[u, v, :3] - frame[u, s, :3]
            gap[:, 2] += -19 - 14 * frame[u, v, 11] + 18 * frame[u, s, 11]
            yaw, pitch = np.deg2rad(frame[u, s, 3:5]).T
            view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            ang = np.rad2deg(np.arccos(((gap * view).sum(1) / np.linalg.norm(gap, axis=1).clip(1)).clip(-1, 1)))
            return np.exp(-ang / 15)

        np.testing.assert_allclose(aim, alignment(now), atol=0.002)
        prior = alignment(old)
        middle = alignment(mid)
        ids = np.full((n, 10, 10), -1)
        ids[u, s, v] = np.arange(len(u))
        wrong = ids[u, s, peer[u, v]]
        assert (wrong >= 0).all()

        def history(z):
            was = prior[z]
            half = middle[z]
            opening = access & ~wall[z, 1]
            closing = ~access & wall[z, 1]
            return np.c_[
                peak(aim * opening),
                peak(half * access),
                peak(was * access),
                peak(aim * closing),
                peak(projected * (aim - half)),
                peak(projected * (half - was)),
                peak(aim * wall[z, 0]),
                peak(half * shot[rev]),
                peak(half * step[rev]),
            ]

        def geometry():
            return np.c_[
                peak(access * (aim > 0.5)),
                peak(access * (aim > 0.8)),
                peak(access * (aim > 0.2)),
                peak(projected * (aim > 0.5)),
                peak(aim * aim),
                peak(aim * aim * access),
            ]

        delta = np.abs((now[h, k, 3:5] - mid[h, k, 3:5] + 180) % 360 - 180)
        move = np.c_[
            delta.clip(0, 40) / 40,
            np.linalg.norm(now[h, k, :3] - mid[h, k, :3], axis=1) / 32,
            (old[h, k, 5] - now[h, k, 5]) / 100,
        ]
        common = np.c_[base, focus, weapon, timing]
        current = np.c_[common, geometry(), move]
        hist = history(np.arange(len(u)))
        variants = {
            "pooled": common,
            "quiet": common,
            "current": current,
            "history": np.c_[current, hist],
            "wrong": np.c_[current, history(wrong)],
            "peer": np.c_[current, hist[alt]],
            "solo": np.c_[base, weapon, timing, move],
        }

        def players(z):
            return np.bincount(h, z, minlength=n)

        if study is not None:
            return study(
                keys,
                events,
                t,
                h,
                k,
                quiet,
                later,
                variants,
                players,
                peak,
                aim,
                access,
                projected,
                rev,
                shot,
                step,
                alt,
            )

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            p,
            rate,
            prob,
            target,
            by_path,
            goal,
            y,
            winner,
            forecast,
            extra,
            context,
            dist,
        ):
            test = use[h] & quiet
            mask = use & (players(quiet) > 0)
            for horizon in [16, 48]:
                fire = later <= horizon
                scores = {}
                predictions = {}
                top = {}
                for name, x in variants.items():
                    train = np.flatnonzero(np.ones_like(quiet) if name == "pooled" else quiet)
                    co = np.vstack(
                        [
                            fit(x[train], fire[train], np.arange(len(train)), w[l : l + 6, h[train]], True, pen=32)
                            for l in range(0, len(w), 6)
                        ]
                    )
                    pr = expit((x * co[fold[h]]).sum(1))
                    predictions[name] = pr
                    # Rank one candidate per eligible read, without using a future event.
                    order = np.lexsort((k, -pr, h))
                    order = order[test[order]]
                    pick = order[np.unique(h[order], return_index=True)[1]]
                    assert len(pick) == mask.sum()
                    result = np.zeros(n)
                    result[h[pick]] = fire[pick]
                    top[name] = result[:, None]
                    good = pick[fire[pick]]
                    ranks.append(
                        dict(
                            split=split,
                            model=name,
                            horizon=horizon,
                            calls=len(pick),
                            hits=len(good),
                            errors=len(pick) - len(good),
                            expected=pr[pick].sum(),
                            with_event=(use & (players(quiet & fire) > 0)).sum(),
                            median_s=np.median(later[good]) / 64,
                            quarter_s=(later[good] >= 16).sum(),
                        )
                    )
                    scores[name] = (players(quiet * (pr - fire) ** 2) / players(quiet).clip(1))[:, None]
                    for cutoff in [0.1, 0.2, 0.35, 0.5, 0.65]:
                        flag = test & (pr >= cutoff)
                        ok = flag & fire
                        alerts.append(
                            dict(
                                split=split,
                                model=name,
                                horizon=horizon,
                                threshold=cutoff,
                                reads=test.sum(),
                                events=(test & fire).sum(),
                                calls=flag.sum(),
                                hits=ok.sum(),
                                errors=(flag & ~fire).sum(),
                                expected=pr[flag].sum(),
                                median_s=np.median(later[ok]) / 64 if ok.any() else np.nan,
                                quarter_s=(ok & (later >= 16)).sum(),
                            )
                        )
                tests = [("history", key) for key in variants if key != "history"] + [
                    ("quiet", "pooled"),
                    ("current", "quiet"),
                ]
                compare(rows, meta, g, mask, 16, "quiet", split, scores, tests, ["fire_" + str(horizon)])
                compare(rows, meta, g, mask, 16, "ranking", split, top, tests, ["top_" + str(horizon)])

                # Test the incremental value of early fire counts on each side.
                def side(z):
                    return np.bincount(2 * h + k // 5, z * quiet, minlength=n * 2).reshape(n, 2)

                design = np.c_[context, extra[np.arange(n), target], side(fire)]
                co = fit(design, y * 0.998 + 0.001, np.arange(n), w, True, pen=30)[fold]
                cut = context.shape[1]
                raw = (context * co[:, :cut]).sum(1)[:, None] + np.einsum("nmk,nk->nm", extra, co[:, cut:-2])
                values = {"site": ((winner - y) ** 2)[:, None]}
                for name, pr in predictions.items():
                    shift = (side(pr) * co[:, -2:]).sum(1)
                    val = (prob * expit(raw + shift[:, None])).sum(1)
                    values[name] = ((val - y) ** 2)[:, None]
                compare(
                    rows,
                    meta,
                    g,
                    use,
                    16,
                    "round",
                    split,
                    values,
                    [("history", "site"), ("history", "pooled"), ("history", "wrong")],
                    ["win_" + str(horizon)],
                )
                print(split, horizon, flush=True)

        return score

    run(chain=chain)
    if study is not None:
        return
    pd.DataFrame(ranks).to_csv(OUT / "worldquiet16_rank.csv", index=False, float_format="%.6f")
    pd.DataFrame(rows).to_csv(OUT / "worldquiet16.csv", index=False, float_format="%.10f")
    pd.DataFrame(alerts).to_csv(OUT / "worldquiet16_alerts.csv", index=False, float_format="%.6f")


if __name__ == "__main__":
    main()
