"""Competing first gun damage, victim death and winner after 16 ticks. Development only."""

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from scipy.special import expit
from worldbroad16 import OUT, compare, core, development, fit
from worldcoversight16 import refresh
from worldcoverturn16 import follow
from worldrefresh16 import main as run


def targets(tick, u, s, v, offset=16):
    d = development()[0]
    ids = (
        d.assign(idx=np.arange(len(d)))
        .groupby(["series", "demo", "round"])
        .idx.transform("min")
        .to_numpy()[core()["r"]]
    )
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    first = np.zeros((len(tick), 10, 10), bool)
    death = np.zeros_like(first)
    for k in np.unique(u):
        lo, hi = np.searchsorted(log[:, 0], [ids[k], ids[k] + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - tick[k] - offset
        valid = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (dt > 0) & (dt <= 64) & (gun == 1)
        hit = valid & (kind == 0) & (hp > 0)
        if not hit.any():
            continue
        now = dt[hit].min()
        pair = np.unique(np.c_[a, b][hit & (dt == now)], axis=0)
        if len(pair) != 1:
            continue
        i, j = pair[0]
        first[k, i, j] = True
        death[k, i, j] = (valid & (kind == 1) & (b == j) & (dt >= now)).any()
    return first[u, s, v], death[u, s, v]


def main(extension=None, prefix="worlddamagepath16", sequence=False, at_kill=False, offset=16, burst=None):
    assert offset == 16 or (offset == 0 and at_kill)
    rows = []
    audit = []
    cache = {}

    def study(
        split,
        meta,
        g,
        mask,
        w,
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
        second,
        lookup,
        tick,
        delta,
        delay,
        trade,
        y,
        context,
        *args,
    ):
        if not cache:
            x = current if at_kill else follow(clocks, tick, actor, dead, current)
            live = x[:, :, 5] > 0
            assert not (live & ~after).any()
            keep = live[row, p] & live[row, q]
            u, s, v = row[keep], p[keep], q[keep]
            cache["data"] = (
                x,
                live,
                u,
                s,
                v,
                refresh(u, s, v, tick, x, live, offset=0 if at_kill else 16),
                targets(tick, u, s, v, offset),
            )
        x, live, u, s, v, (data, index), (first, death) = cache["data"]
        ix, group = np.unique(u, return_inverse=True)
        assert (np.diff(group) >= 0).all()
        n = len(g)

        def total(z):
            return np.bincount(u, z, minlength=n)

        use = mask & (total(np.ones(len(u))) > 0)
        weights = w[:, ix]
        assert not w[fold[use], np.flatnonzero(use)].any()
        sign = np.where(s < 5, 1.0, -1.0)
        rev = index[u, v, s]
        swap = index[u, rotate(live)[u, s], v]
        np.testing.assert_array_equal(np.sort(swap), np.arange(len(u)))
        gap = x[u, v, :3] - x[u, s, :3]
        gap[:, 2] -= 19
        dist = np.linalg.norm(gap, axis=1).clip(1)

        def aim(state):
            yaw, pitch = np.deg2rad(state[u, s, 3:5]).T
            view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
            angle = np.rad2deg(np.arccos(((view * gap).sum(1) / dist).clip(-1, 1)))
            return np.exp(-angle / 15)

        old = aim(designs["motion"][0] if at_kill else current)
        fresh = aim(x)
        hp = x[u, s, 5] / 100
        base = np.c_[
            np.ones(len(u)),
            sign,
            hp,
            hp[rev],
            s == actor[u],
            v == actor[u],
            np.exp(-dist / 650),
            data["hit"],
            old,
            old[rev],
        ]
        update = np.c_[base, fresh, fresh[rev]]
        np.testing.assert_allclose(data["flash"][:, 1], fresh * data["flash"][:, 0])
        z = np.c_[update, data["flash"]]

        def race(mat):
            coef = np.vstack(
                [fit(mat, first, group, weights[k : k + 5], True, pen=30) for k in range(0, len(weights), 5)]
            )
            odds = np.exp((mat * coef[fold[u]]).sum(1))
            return odds / (1 + total(odds)[u])

        def convert(mat):
            obs = np.flatnonzero(first)
            beta = fit(mat[obs], death[obs], np.arange(len(obs)), w[:, u[obs]], True, pen=30)
            return expit((mat * beta[fold[u]]).sum(1))

        def side(values):
            return (live * values).reshape(n, 2, 5).sum(2)

        fields = np.c_[context, side(live), side(x[:, :, 5]) / 100, side(x[:, :, 6]) / 100, actor < 5]
        for val in [fresh, data["flash"][:, 0], data["flash"][:, 1], data["hit"][:, :2].sum(1)]:
            fields = np.c_[fields, total(val), total(val * sign)]
        observed = np.c_[total(first * sign), total(death * sign)]
        assert (total(first) <= 1).all()

        def winner(mat):
            return fit(mat[ix], y[ix] * 0.998 + 0.001, np.arange(len(ix)), weights, True, pen=30)[fold]

        direct = expit((fields * winner(fields)).sum(1))
        co = winner(np.c_[fields, observed])
        null = (co[:, :-2] * fields).sum(1)
        quiet = expit(null)
        losses = {}

        def score(name, prob, conv):
            fatal = prob * conv
            assert (total(prob) <= 1).all()
            event = expit(null[u] + sign * co[u, -2])
            lethal = expit(null[u] + sign * co[u, -2:].sum(1))
            pred = quiet + total(prob * (event - quiet[u]) + fatal * (lethal - event))
            assert ((pred >= 0) & (pred <= 1)).all()

            def loss(a, b):
                return total((a - b) ** 2) + (total(a) - total(b)) ** 2

            losses[name] = np.c_[loss(prob, first), loss(fatal, death), (pred - y) ** 2]
            audit.append(
                dict(
                    split=split,
                    model=name,
                    reads=use.sum(),
                    hits=total(first)[use].sum(),
                    fatal=total(death)[use].sum(),
                    pred_hits=total(prob)[use].sum(),
                    pred_fatal=total(fatal)[use].sum(),
                )
            )

        for name, mat in [("stale", base), ("fresh", update), ("smoke", np.c_[update, data["sight"]]), ("flash", z)]:
            prob = race(mat)
            conv = convert(mat)
            score(name, prob, conv)
        score("swap", prob[swap], conv[swap])
        tests = [("flash", k) for k in ["stale", "fresh", "smoke", "swap"]]
        compare(rows, meta, g, use, offset, "path", split, losses, tests, ["pair", "fatal_pair", "winner"])
        wins = {k: val[:, 2:] for k, val in losses.items()}
        wins["direct"] = ((direct - y) ** 2)[:, None]
        wins["zero"] = ((quiet - y) ** 2)[:, None]
        compare(
            rows, meta, g, use, offset, "control", split, wins, [("flash", "direct"), ("flash", "zero")], ["winner"]
        )
        if burst is not None:
            assert at_kill and offset == 0
            burst(
                rows,
                split,
                meta,
                g,
                use,
                u,
                s,
                v,
                tick,
                first,
                z,
                rev,
                swap,
                aim(designs["motion"][1]),
                prob,
                conv,
                total,
                race,
                score,
                losses,
                wins,
                designs["motion"],
                current,
                value_inputs=(fields, winner, observed, sign, y),
            )
        if extension is not None:
            extension(
                rows,
                split,
                meta,
                g,
                use,
                x,
                live,
                u,
                s,
                v,
                actor,
                data,
                index,
                first,
                death,
                sign,
                total,
                fields,
                winner,
                prob,
                conv,
                y,
                wins,
                **(dict(tick=tick, w=w, fold=fold, z=z) if sequence else {}),
            )
        print(split, audit[-1], flush=True)

    run(study, motion=at_kill)
    for k, values in [("scores", rows), ("audit", audit)]:
        pd.DataFrame(values).to_csv(OUT / f"{prefix}_{k}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
