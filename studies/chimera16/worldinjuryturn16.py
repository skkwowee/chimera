"""Landmark at +16 ticks before a teammate hits back. Development only."""

import numpy as np
import pandas as pd
from crocoiteonsetrays16 import cast
from scipy.special import expit
from worldinjuryorder16 import deaths
from worldinjuryresponder16 import OUT, compare, events, fit, folds, load_forecasts, panel, responses, rotate


def main(extension=None, prefix="worldinjuryturn16"):
    z, d, bank, _, after, line, aim, *_ = panel()
    r, i, j = z["r"], z["i"], z["j"]
    q = np.arange(len(r))
    wait = responses(z)
    hit, _ = events(z, wait, end=0)
    vt, at, helper, _ = deaths(z)

    def frame(t):
        k = np.searchsorted(z["off"], t)
        assert z["off"][k] == t
        return z["x"][:, k]

    mid, now = frame(8), frame(16)
    alive = now[:, :, 5] > 0
    live = alive & (np.arange(10) // 5 == j[:, None] // 5) & (np.arange(10) != j[:, None])
    keep = (vt > 16) & (at > 16) & alive[q, i] & alive[q, j] & live.any(1) & ((wait == 0) | (wait > 0.25))
    assert (after[q, i, 5][keep] > 0).all() and (after[q, j, 5][keep] > 0).all()
    u, s = np.where(keep[:, None] & live)
    idx, h = np.unique(u, return_inverse=True)

    def total(x):
        return np.bincount(u, x, minlength=len(r))

    rescue = np.zeros_like(hit)
    past = np.zeros((*hit.shape, 3))
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    for k in idx:
        lo, hi = np.searchsorted(log[:, 0], [r[k], r[k] + 1])
        _, t, a, b, gun, kind, hp = log[lo:hi].T
        dt = t - z["t"][k]
        recent = (dt >= -15) & (dt <= 16)
        past[k, a[recent & (kind == 2) & (gun == 1) & (a >= 0)], 0] = 1
        past[k, a[recent & (kind == 3) & (a >= 0)], 1] = 1
        np.add.at(past[k, :, 2], b[recent & (kind == 0) & (b >= 0)], hp[recent & (kind == 0) & (b >= 0)] / 100)
        if vt[k] > 64:
            rescue[
                k,
                a[
                    (dt > 16)
                    & (dt <= 64)
                    & (kind == 1)
                    & (gun == 1)
                    & (b == i[k])
                    & (a >= 0)
                    & (a // 5 == j[k] // 5)
                    & (a != j[k])
                ],
            ] = 1
    np.testing.assert_array_equal(total(rescue[u, s])[keep], ((vt > 64) & (helper > 0))[keep])
    truth = hit[u, s] / hit.sum(1)[u].clip(1)
    np.testing.assert_allclose(total(truth)[keep], (wait > 0)[keep])
    rays = cast(d, z, 16)
    clear = rays[u, s, i[u], 0] & (now[u, s, 14] < 0.1)

    def arc(a, b):
        return np.arccos((a * b).sum(1).clip(-1, 1))

    def angles(x):
        yaw, pitch = np.deg2rad(x[u, s, 3:5]).T
        view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        gap = x[u, i[u], :3] - x[u, s, :3]
        gap[:, 2] -= 19
        dist = np.linalg.norm(gap, axis=1).clip(1)
        return view, gap / dist[:, None], dist

    a, b, _ = angles(after)
    m, n, _ = angles(mid)
    c, e, dist = angles(now)

    def focus(view, direction):
        return np.exp(-arc(view, direction) * 180 / np.pi / 15)

    start = focus(a, b)
    end = focus(c, e)
    turns = np.c_[arc(a, b) - arc(c, b), focus(c, b) - start, clear * (focus(c, b) - start)]
    settle = np.c_[focus(m, n), arc(a, m) - arc(m, c), end * arc(m, c), focus(m, n) * end]
    swap = rotate(u)
    sign = np.where(j < 5, 1, -1)
    state = np.c_[
        bank["current"], now[q, i, 5] / 100, now[q, j, 5] / 100, live.sum(1), alive[:, :5].sum(1), alive[:, 5:].sum(1)
    ]
    context = np.c_[
        state[u],
        line[u, s, i[u]],
        aim[u, s, i[u]],
        start,
        arc(a, b),
        now[u, s, 5] / 100,
        now[u, s, 8].clip(0, 30) / 30,
        dist / 1000,
        clear,
        rays[u, s, i[u], 1],
        now[u, s, 14].clip(0, 1),
        past[u, s],
        np.linalg.norm(now[u, s, :3] - after[u, s, :3], axis=1) / 64,
        arc(a, c),
    ]
    current = np.c_[context, end, end * clear, arc(c, e)]
    variants = dict(
        base=context,
        turn=np.c_[context, turns],
        peer=np.c_[context, turns[swap]],
        current=current,
        path=np.c_[current, turns, settle],
    )
    tests = [("turn", "base"), ("turn", "peer"), ("current", "base"), ("path", "current")]
    tasks = [("hit", truth, wait * 64, hit.sum(1) <= 1), ("rescue", rescue[u, s], at, rescue.sum(1) <= 1)]
    if extension is not None:
        variants, tests, extra = extension(d, z, u, s, after, mid, now, rays, current, end, clear, arc, focus)
        tasks.extend(extra)
    win = d.win.to_numpy()[r]
    direct = np.c_[
        state, sign, np.column_stack([total(sign[u] * col) for col in variants["path"][:, state.shape[1] :].T])
    ]
    rows = []
    audit = []
    for split in ["teams", "maps", "strict"]:
        mask, blocks = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), mask)
        for tr, te in zip(train, test, strict=True):
            assert not np.isin(r[te], r[tr]).any()
        fold = test.argmax(0)
        use = mask & keep
        w = train * keep / np.bincount(r[keep], minlength=len(d))[r].clip(1)

        def model(x, y, g, weights):
            return np.vstack([fit(x, y, g, weights[k : k + 4], True, pen=30) for k in range(0, len(weights), 4)])

        baseline = expit((direct * model(direct, 0.998 * win + 0.001, q, w)[fold]).sum(1))
        for label, y, lag, unique in tasks:
            obs = total(y)
            co = model(np.c_[direct, sign * obs], 0.998 * win + 0.001, q, w)[fold]
            raw = (direct * co[:, :-1]).sum(1)
            scores = {}
            winners = {"direct": ((baseline - win) ** 2)[:, None]}
            for name, x in variants.items():
                rate = np.exp((x * model(x, y, h, w[:, idx])[fold[u]]).sum(1))
                p = rate / (1 + total(rate)[u])
                event = total(p)
                scores[name] = np.c_[total((p - y) ** 2) + (event - obs) ** 2, (event - obs) ** 2]
                pred = expit(raw) * (1 - event) + expit(raw + sign * co[:, -1]) * event
                winners[name] = ((pred - win) ** 2)[:, None]
                for cutoff in [0.05, 0.2]:
                    take = use[u] & (p >= cutoff) & unique[u]
                    ok = take & (y == 1)
                    audit.append(
                        dict(
                            split=split,
                            label=label,
                            model=name,
                            cutoff=cutoff,
                            reads=use.sum(),
                            events=obs[use].sum(),
                            expected=event[use].sum(),
                            calls=take.sum(),
                            correct=ok.sum(),
                            false=(take & ~ok).sum(),
                            forecast=p[take].sum(),
                            half=(ok & (lag[u] >= 48)).sum(),
                        )
                    )
            compare(rows, d, r, use, 16, label, split, scores, tests, ["player", "event"])
            compare(rows, d, r, use, 16, label, split, winners, tests + [("path", "direct")], ["winner"])
            print(audit[-1], flush=True)
    for suffix, data in [("scores", rows), ("calls", audit)]:
        pd.DataFrame(data).to_csv(OUT / f"{prefix}_{suffix}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
