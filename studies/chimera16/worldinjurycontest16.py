"""First damage involving the original shooter after 250 ms. Development only."""

import numpy as np
import pandas as pd
from crocoiteonsetrays16 import cast
from scipy.special import expit
from worldinjuryturn16 import OUT, compare, deaths, fit, folds, load_forecasts, panel, responses, rotate


def main(extension=None, prefix="worldinjurycontest16"):
    z, d, bank, _, after, line, aim, *_ = panel()
    r, i, j = z["r"], z["i"], z["j"]
    q = np.arange(len(r))
    wait = responses(z)
    vt, at, *_ = deaths(z)
    k = np.searchsorted(z["off"], 16)
    assert z["off"][k] == 16
    x = z["x"][:, k]
    alive = x[:, :, 5] > 0
    opp = alive & (np.arange(10) // 5 == j[:, None] // 5)
    keep = (vt > 16) & (at > 16) & alive[q, i] & alive[q, j] & (opp.sum(1) > 1) & ((wait == 0) | (wait > 0.25))
    u, v = np.where(keep[:, None] & opp)
    u, v = np.repeat(u, 2), np.repeat(v, 2)
    outgoing = np.arange(len(u)) % 2 == 1
    a, b = np.where(outgoing, i[u], v), np.where(outgoing, v, i[u])
    cause = 2 * (v != j[u]).astype(int) + outgoing
    order = np.argsort(4 * u + cause, kind="stable")
    u, v, a, b, cause = [arr[order] for arr in (u, v, a, b, cause)]
    ix, h = np.unique(u, return_inverse=True)

    def total(values):
        return np.bincount(u, values, minlength=len(q))

    def mass(values):
        return np.bincount(4 * u + cause, values, minlength=4 * len(q)).reshape(-1, 4)

    assert (mass(np.ones(len(u)))[keep] > 0).all()
    swap = rotate(4 * u + cause)
    past = np.zeros((len(q), 10, 3))
    truth = np.zeros((len(q), 10, 10), bool)
    lag = np.zeros(len(q))
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for t in ix:
        lo, hi = np.searchsorted(log[:, 0], [r[t], r[t] + 1])
        _, stamp, src, dst, gun, kind, hp = log[lo:hi].T
        dt = stamp - z["t"][t]
        prev = (dt > 0) & (dt <= 16) & (src >= 0)
        past[t, src[prev & (kind == 2) & (gun == 1)], 0] = 1
        past[t, src[prev & (kind == 3)], 1] = 1
        np.add.at(past[t, :, 2], dst[prev & (kind == 0) & (dst >= 0)], hp[prev & (kind == 0) & (dst >= 0)] / 100)
        valid = (
            (dt > 16)
            & (dt <= 64)
            & (kind == 0)
            & (gun == 1)
            & (hp > 0)
            & (src >= 0)
            & (dst >= 0)
            & (src < 10)
            & (dst < 10)
            & (src // 5 != dst // 5)
            & ((src == i[t]) | (dst == i[t]))
        )
        if valid.any():
            lag[t] = dt[valid].min()
            take = valid & (dt == lag[t])
            truth[t, src[take], dst[take]] = True
    count = truth.sum((1, 2))
    y = truth[u, a, b] / count[u].clip(1)
    np.testing.assert_allclose(total(y), lag > 0)
    rays = cast(d, z, 16)

    def features(s, t):
        yaw, pitch = np.deg2rad(x[u, s, 3:5]).T
        view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        gap = x[u, t, :3] - x[u, s, :3]
        gap[:, 2] -= 19
        err = np.arccos(((view * gap).sum(1) / np.linalg.norm(gap, axis=1).clip(1)).clip(-1, 1))
        clear = rays[u, s, t, 0] & (x[u, s, 14] < 0.1)
        focus = np.exp(-err * 180 / np.pi / 15)
        return np.c_[
            x[u, s, 5] / 100,
            x[u, s, 7] / 4500,
            x[u, s, 8].clip(0, 30) / 30,
            x[u, s, 14].clip(0, 1),
            past[u, s],
            np.linalg.norm(x[u, s, :3] - after[u, s, :3], axis=1) / 64,
            line[u, s, t],
            aim[u, s, t],
            clear,
            rays[u, s, t, 1],
            focus,
            focus * clear,
            err,
        ]

    src, dst = features(a, b), features(b, a)
    types = np.eye(4)[cause]
    side = np.where(j < 5, 1, -1)
    state = np.c_[bank["current"], x[q, i, 5] / 100, x[q, j, 5] / 100, alive[:, :5].sum(1), alive[:, 5:].sum(1)]
    edge = np.c_[src, dst, np.linalg.norm(x[u, a, :3] - x[u, b, :3], axis=1) / 1000, src[:, -2] * dst[:, -2]]
    design = np.c_[
        np.ones(len(u)), types[:, 1:], edge, types[:, 1:] * src[:, -2, None], types[:, 1:] * dst[:, -2, None], side[u]
    ]
    direct = np.c_[state, side, np.column_stack([mass(col * side[u])[:, [0, 2]] for col in edge.T])]
    win = d.win.to_numpy()[r]
    obs = mass(y)
    rows = []
    calls = []
    for split in ["teams", "maps", "strict"]:
        mask, blocks = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), mask)
        for tr, te in zip(train, test, strict=True):
            assert not np.isin(r[te], r[tr]).any()
        use = mask & keep
        fold = test.argmax(0)
        w = train * keep / np.bincount(r[keep], minlength=len(d))[r].clip(1)

        def model(x, y, g, weights):
            return np.vstack([fit(x, y, g, weights[k : k + 4], True, pen=30) for k in range(0, len(weights), 4)])

        def forecast(groups, weights, fold=fold):
            co = model(design, y, groups, weights)
            rate = np.exp((design * co[fold[u]]).sum(1))
            return rate / (1 + np.bincount(groups, rate)[groups])

        joint = forecast(h, w[:, ix])
        if extension is not None:
            extension(
                rows,
                calls,
                d,
                r,
                z,
                u,
                a,
                b,
                ix,
                q,
                use,
                split,
                w,
                fold,
                model,
                design,
                direct,
                win,
                cause,
                side,
                lag,
                count,
                joint,
                y,
                mass,
                total,
                swap,
            )
            continue
        separate = forecast(4 * h + cause, np.repeat(w[:, ix], 4, axis=1))
        independent = separate / total(separate)[u].clip(1)
        target = 0.998 * win + 0.001
        base = expit((direct * model(direct, target, q, w)[fold]).sum(1))
        co = model(np.c_[direct, obs * side[:, None]], target, q, w)[fold]
        logit = (direct * co[:, :-4]).sum(1)
        delta = expit(logit[:, None] + side[:, None] * co[:, -4:]) - expit(logit)[:, None]
        scores = {}
        winners = {"direct": ((base - win) ** 2)[:, None]}
        for name, p in dict(joint=joint, separate=independent, peer=joint[swap]).items():
            m = mass(p)
            assert (m.sum(1) <= 1 + 1e-8).all()
            err = m - obs
            null = err.sum(1) ** 2
            scores[name] = np.c_[total((p - y) ** 2) + null, (err**2).sum(1) + null, null, err**2]
            pred = expit(logit) + (m * delta).sum(1)
            winners[name] = ((pred - win) ** 2)[:, None]
            peak = np.zeros(len(q))
            np.maximum.at(peak, u, p)
            pick = np.full(len(q), len(u))
            sel = p == peak[u]
            np.minimum.at(pick, u[sel], np.flatnonzero(sel))
            for cutoff in [0.2, 0.5]:
                take = use & (count <= 1) & (peak >= cutoff)
                ok = take & (np.r_[y, 0][pick] == 1)
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=cutoff,
                        reads=use.sum(),
                        ties=(use & (count > 1)).sum(),
                        events=(use & (count > 0)).sum(),
                        expected=m[use].sum(),
                        overfull=(use & (total(separate) > 1)).sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        forecast=peak[take].sum(),
                        half=(ok & (lag >= 48)).sum(),
                    )
                )
        np.testing.assert_allclose(scores["joint"][:, 1:], scores["peer"][:, 1:], atol=1e-9)
        compare(
            rows,
            d,
            r,
            use,
            16,
            "race",
            split,
            scores,
            [("joint", "separate"), ("joint", "peer")],
            ["edge", "cause", "no_event", "reply", "continue", "help", "switch"],
        )
        compare(rows, d, r, use, 16, "value", split, winners, [("joint", "direct"), ("joint", "separate")], ["winner"])
        print(split, calls[-6], flush=True)
    for suffix, data in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(data).to_csv(OUT / f"{prefix}_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
