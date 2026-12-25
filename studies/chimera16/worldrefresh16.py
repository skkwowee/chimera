"""Update the second kill forecast at an observed first kill. Development only."""

import numpy as np
import pandas as pd
from crocoitefeedraw16 import OFF, ROOT
from gapfresh16 import rotate
from worldbroad16 import OUT, compare, core, fit
from worldrotategate16 import main as run


def main(study=None, motion=False):
    rows = []
    calls = []
    t = core()

    def chain(d, r, old, now, u, s, v, rev, edge, wall, ready, aim, dt, first, second, i, j, opener, lookup, sets):
        n = len(r)
        ix = np.arange(n)

        def group(x):
            return np.bincount(u, x, minlength=n)

        actor = group(first * s).astype(int)
        dead = group(first * v).astype(int)
        delta = group(first * dt).astype(int)
        tick = t["tick"] + delta
        frames = np.zeros((n, 3, 10, 15), "f")
        assert (OFF[[1, 3, 4]] == [-16, -1, 0]).all()
        matched = np.zeros(n, bool)
        for (series, demo), ids in d.iloc[r].groupby(["series", "demo"]).indices.items():
            with np.load(ROOT / f"{series}_{demo}.npz") as f:
                index = {(time, k, l): h for h, (time, k, l) in enumerate(zip(f["t"], f["p"], f["w"], strict=True))}
                pose = f["x"][:, [1, 3, 4]]
                for a in ids[delta[ids] > 32]:
                    h = index.get((tick[a], actor[a], dead[a]))
                    if h is None:
                        continue
                    frames[a] = pose[h]
                    matched[a] = True
        live = old[:, :, 5] > 0
        after = live.copy()
        after[ix, dead] = False
        matched &= ((frames[:, 2, :, 5] > 0) == after).all(1)
        matched &= ((frames[:, :2, :, 5] > 0) == live[:, None]).all((1, 2))
        matched &= ~frames[:, 2, :, 13].any(1) & (delta < 128)
        pair = first[i] & matched[u[i]]
        a, b = i[pair], j[pair]
        clocks, h = np.unique(u[b], return_inverse=True)
        eligible = np.zeros(n, bool)
        eligible[clocks] = True
        assert (dt[b][second[b]] > delta[u[b]][second[b]]).all()
        p, q = s[b], v[b]
        row = u[b]
        role = np.c_[s[a] == p, s[a] == q, s[a] // 5 == p // 5]
        prior, one, current = frames.transpose(1, 0, 2, 3)
        peer = rotate(after)

        def features(state, angles):
            def direction(x, y):
                gap = state[row, y, :3] - state[row, x, :3]
                gap[:, 2] -= 19
                dist = np.linalg.norm(gap, axis=1).clip(1)
                yaw, pitch = np.deg2rad(angles[row, x]).T
                view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
                deg = np.rad2deg(np.arccos(((gap * view).sum(1) / dist).clip(-1, 1)))
                return np.c_[
                    np.exp(-dist / 650),
                    deg / 100,
                    np.exp(-deg / 15),
                    np.exp(-deg / 3),
                    state[row, x, 5] / 100,
                    state[row, x, 8] > 0,
                    state[row, x, 9],
                    state[row, x, 14].clip(0, 1),
                ]

            return np.c_[direction(p, q), direction(q, p)]

        initial = now[:, :, 3:5]
        end = current[:, :, 3:5]
        change = (end - initial + 180) % 360 - 180
        wrong = initial + change[ix[:, None], peer]
        wrong[:, :, 1] = wrong[:, :, 1].clip(-89, 89)
        base = np.c_[edge[b], role, np.log((128 - delta[row]) / 64)]
        designs = {
            "fixed": base,
            "prior": np.c_[base, features(prior, prior[:, :, 3:5])],
            "one": np.c_[base, features(one, one[:, :, 3:5])],
            "state": np.c_[base, features(current, initial)],
            "update": np.c_[base, features(current, end)],
            "peer": np.c_[base, features(current, wrong)],
        }

        if motion:
            designs["motion"] = (prior, one)

        def total(x):
            return np.bincount(row, x, minlength=n)

        trade = total(second[b] * role[:, 1])
        repeat = total(second[b] * role[:, 0])
        delay = (group(dt * second) - delta) / 64

        def score(
            split,
            meta,
            g,
            use,
            w,
            fold,
            first_prob,
            second_rate,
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
            mask = use & eligible
            weights = np.stack([z / np.bincount(g, weights=z, minlength=len(meta))[g].clip(1e-9) for z in w * eligible])
            if study is not None:
                return study(
                    split,
                    meta,
                    g,
                    mask,
                    weights,
                    fold,
                    clocks,
                    h,
                    row,
                    p,
                    q,
                    actor,
                    dead,
                    after,
                    current,
                    role,
                    designs,
                    second[b],
                    lookup,
                    tick,
                    delta,
                    delay,
                    trade,
                    y,
                    context,
                    extra,
                    target,
                    forecast,
                )
            losses = {}
            for name, x in designs.items():
                co = fit(x, second[b], h, weights[:, clocks], True, pen=32)[fold[row]]
                rate = np.exp((x * co).sum(1))
                pred = rate / (1 + total(rate)[row])
                mass = total(pred)
                side = np.zeros_like(prob)
                side[ix, 1 + dead] = 1 - mass
                np.add.at(side, (row, lookup[dead[row], q]), pred)
                np.testing.assert_allclose(side.sum(1), 1)
                win = forecast(extra, prob=side)
                reply = total(pred * role[:, 1])
                again = total(pred * role[:, 0])
                loss = total((pred - second[b]) ** 2) + (mass - total(second[b])) ** 2
                losses[name] = np.c_[loss, (reply - trade) ** 2, (again - repeat) ** 2, (win - y) ** 2]
                for kind, risk, label in [("trade", reply, trade), ("repeat", again, repeat)]:
                    for cutoff in [0.25, 0.5]:
                        cand = np.flatnonzero(mask & (risk >= cutoff))
                        seq = cand[np.argsort(tick[cand], kind="stable")]
                        _, pick = np.unique(g[seq], return_index=True)
                        sel = seq[pick]
                        good = sel[label[sel] > 0]
                        calls.append(
                            dict(
                                split=split,
                                model=name,
                                event=kind,
                                threshold=cutoff,
                                rounds=len(np.unique(g[mask])),
                                calls=len(sel),
                                hits=len(good),
                                errors=len(sel) - len(good),
                                expected=risk[sel].sum(),
                                median_s=np.median(delay[good]) if len(good) else np.nan,
                                half_s=(delay[good] >= 0.5).sum(),
                                one_s=(delay[good] >= 1).sum(),
                            )
                        )
            tests = [("update", k) for k in ["fixed", "prior", "one", "state", "peer"]] + [
                ("one", "fixed"),
                ("state", "fixed"),
            ]
            compare(rows, meta, g, mask, 16, "reply", split, losses, tests, ["edge", "trade", "repeat", "winner"])
            print(split, mask.sum(), trade[mask].sum(), repeat[mask].sum(), flush=True)

        return score

    run(chain=chain)
    if study is not None:
        return
    pd.DataFrame(rows).to_csv(OUT / "worldrefresh16.csv", index=False, float_format="%.10f")
    pd.DataFrame(calls).to_csv(OUT / "worldrefresh16_calls.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    main()
