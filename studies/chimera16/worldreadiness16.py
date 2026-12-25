"""Predicting imminent fire and the next killer from weapon and engagement history. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from startcover16 import clouds, obscured
from worldbroad16 import OUT, compare, core, fit
from worldemission16 import signals
from worldmany16 import race
from worldproject16 import project
from worldrotategate16 import main as run


def main(fire_only=False, disengage=None):
    slices = []
    parts = []
    rows = []
    alerts = []
    choices = []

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
            future = legal & (dt0 > 0) & (dt0 <= 16)
            np.minimum.at(last[q], src[prev], -dt0[prev])
            np.minimum.at(next_fire[q], src[future], dt0[future])
            np.add.at(burst[q], src[prev & (dt0 > -16)], 1)
        np.testing.assert_array_equal(burst > 0, cue[:, :, 0])
        later = next_fire[h, k]
        fire = later <= 16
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
        variants = {
            "context": np.c_[base, focus],
            "weapon": np.c_[base, focus, weapon],
            "burst": np.c_[base, focus, timing],
            "both": np.c_[base, focus, weapon, timing],
            "peer": np.c_[base, focus, weapon[alt], timing[alt]],
            "solo": np.c_[base, weapon, timing],
        }

        def total(z):
            return np.bincount(u, z, minlength=n)

        def players(z):
            return np.bincount(h, z, minlength=n)

        killer = count(first)
        attack = v == opener[u]
        trade = total((dt <= 128) & attack)
        lead = total(dt * (dt <= 128) * attack)

        if disengage is not None:
            return disengage(
                d, r, t, old, now, u, s, v, aim, active, access, opener, idx, variants, fire, recent, trade, lead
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
            losses = {}
            scores = {}
            masks = {"active": recent < 16, "pause": (recent >= 16) & (recent < 64), "quiet": recent >= 64}
            groups = {key: {} for key in masks}
            test = use[h]
            for name, x in variants.items():
                co = np.vstack(
                    [fit(x, fire, np.arange(len(h)), w[l : l + 6, h], True, pen=32) for l in range(0, len(w), 6)]
                )
                pr = expit((x * co[fold[h]]).sum(1))
                scores[name] = (players((pr - fire) ** 2) / live.sum(1))[:, None]
                for scope, mask in masks.items():
                    groups[scope][name] = (players(mask * (pr - fire) ** 2) / players(mask).clip(1))[:, None]
                    selected = test & mask
                    for cutoff in [0.2, 0.5]:
                        flag = selected & (pr >= cutoff)
                        ok = flag & fire
                        slices.append(
                            dict(
                                split=split,
                                model=name,
                                scope=scope,
                                threshold=cutoff,
                                reads=selected.sum(),
                                events=(selected & fire).sum(),
                                calls=flag.sum(),
                                hits=ok.sum(),
                                errors=(flag & ~fire).sum(),
                                expected=pr[flag].sum(),
                                median_s=np.median(later[ok]) / 64 if ok.any() else np.nan,
                            )
                        )
                for cutoff in [0.2, 0.5, 0.75]:
                    flag = test & (pr >= cutoff)
                    ok = flag & fire
                    choices.append(
                        dict(
                            split=split,
                            model=name,
                            threshold=cutoff,
                            reads=test.sum(),
                            events=(test & fire).sum(),
                            calls=flag.sum(),
                            hits=ok.sum(),
                            errors=(flag & ~fire).sum(),
                            expected=pr[flag].sum(),
                            median_s=np.median(later[ok]) / 64,
                        )
                    )
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "fire",
                split,
                scores,
                [("both", key) for key in variants if key != "both"] + [("weapon", "context"), ("burst", "context")],
                ["fire"],
            )
            for scope, mask in masks.items():
                compare(
                    parts,
                    meta,
                    g,
                    use & (players(mask) > 0),
                    16,
                    scope,
                    split,
                    groups[scope],
                    [("both", key) for key in ["context", "solo", "peer", "weapon", "burst"]],
                    ["fire"],
                )
            if fire_only:
                return

            def evaluate(name, a):
                stop = a / (1 + np.bincount(i, rate, minlength=len(a)))
                joint = stop[i] * rate
                q = np.zeros_like(prob)
                q[:, 0] = 1 - total(a)
                np.add.at(q, (u, 1 + v), stop)
                np.add.at(q, (u[i], lookup[v[i], v[j]]), joint)
                np.testing.assert_allclose(q.sum(1), 1)
                win = forecast(extra, prob=q)
                if name == "base":
                    np.testing.assert_allclose(win, winner)
                risk = (q @ sets)[np.arange(n), opener]
                err = a - first
                losses[name] = np.c_[
                    total(err**2) + total(err) ** 2,
                    players((count(a) - killer) ** 2) + total(err) ** 2,
                    (risk - trade) ** 2,
                    (win - y) ** 2,
                ]
                flag = use & (risk >= 0.5)
                ok = flag & (trade > 0)
                alerts.append(
                    dict(
                        split=split,
                        model=name,
                        calls=flag.sum(),
                        hits=ok.sum(),
                        errors=(flag & ~ok).sum(),
                        expected=risk[flag].sum(),
                        median_s=np.median(lead[ok] - 16) / 64,
                    )
                )
                print(split, name, flush=True)

            evaluate("base", p)
            for key, z in [
                ("weapon", weapon),
                ("burst", timing),
                ("both", np.c_[weapon, timing]),
                ("peer", np.c_[weapon[alt], timing[alt]]),
            ]:
                a = race(np.c_[edge, z[idx[u, s]]], first, u, w, fold)
                evaluate(key, a)
                if key == "both":
                    scale = count(a)[idx[u, s]] / count(p)[idx[u, s]]
                    evaluate("shooter", p * scale * total(p)[u] / total(a)[u])
            compare(
                rows,
                meta,
                g,
                use,
                16,
                "all",
                split,
                losses,
                [(k, "base") for k in losses if k != "base"] + [("both", k) for k in ["weapon", "burst", "peer"]],
                ["pair", "killer", "trade", "win"],
            )

        return score

    run(chain=chain)
    if disengage is not None:
        return
    pd.DataFrame(parts).to_csv(OUT / "worldreadiness16_history.csv", index=False, float_format="%.10f")
    pd.DataFrame(slices).to_csv(OUT / "worldreadiness16_slices.csv", index=False, float_format="%.10f")
    if fire_only:
        return
    for suffix, table in [("", rows), ("_fire", choices), ("_alerts", alerts)]:
        pd.DataFrame(table).to_csv(OUT / ("worldreadiness16" + suffix + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--fire-only", action="store_true")
    main(parser.parse_args().fire_only)
