"""Delayed first responder with no discharge through impact. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worlddamagerescue16 import rotate
from worldinjuryangles16 import OUT, compare, fit, folds, load_forecasts, panel, responses
from worldinjuryresponder16 import events


def main(extension=None, prefix="worldinjurydelayed16", paired=False):
    rays = {} if paired else None
    z, d, bank, x, after, line, aim, old, earlier, _ = panel(rays)
    r, i, j = z["r"], z["i"], z["j"]
    q = np.arange(len(r))
    wait = responses(z)
    y, past = events(z, wait, end=0)
    _, previous = events(z, wait)
    slot = np.arange(10)
    live = (after[:, :, 5] > 0) & (slot // 5 == j[:, None] // 5) & (slot != j[:, None])
    assert not (y.astype(bool) & ~live).any()
    quiet = live & (past[:, :, 0] == 0)
    u, s = np.where(quiet)
    ids, h = np.unique(u, return_inverse=True)

    def total(a):
        return np.bincount(u, a, minlength=len(r))

    count = quiet.sum(1)
    ties = y.sum(1) > 1
    truth = y[u, s] / y.sum(1)[u].clip(1) * (wait[u] > 0.25)
    was = ((y * (previous[:, :, 0] == 0)).sum(1) > 0) & (wait > 0.25)
    outcome = total(truth)
    assert (outcome <= 1).all()
    base = bank["current"]
    geom = np.c_[line[u, s, i[u]], aim[u, s, i[u]], line[u, i[u], s], aim[u, i[u], s]]

    def at(offset):
        k = np.searchsorted(z["off"], offset)
        assert z["off"][k] == offset
        return z["x"][:, k]

    def angles(frame):
        yaw, pitch = np.deg2rad(frame[u, s, 3:5]).T
        view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        gap = frame[u, i[u], :3] - frame[u, s, :3]
        gap[:, 2] -= 19
        dist = np.linalg.norm(gap, axis=1).clip(1)
        return view, gap / dist[:, None], dist

    def arc(a, b):
        return np.arccos((a * b).sum(1).clip(-1, 1))

    v, bearing, dist = angles(x)
    error = arc(v, bearing)

    def movement(a, b):
        va, ba, _ = angles(a)
        vb, bb, _ = angles(b)
        delta = b[u, s, :3] - a[u, s, :3]
        foe = b[u, i[u], :3] - a[u, i[u], :3]
        speed = np.linalg.norm(delta, axis=1)
        ok = (speed < 100) & (np.linalg.norm(foe, axis=1) < 100) & (a[u, s, 5] > 0) & (a[u, i[u], 5] > 0)
        move = np.c_[speed, (delta * bb).sum(1), np.linalg.norm(foe, axis=1), (foe * bb).sum(1)] / 32
        turn = np.c_[
            arc(va, vb),
            arc(va, ba) - arc(vb, bb),
            np.linalg.norm((vb - va) - (bb - ba), axis=1),
            abs(a[u, s, 4] - b[u, s, 4]) / 90,
        ]
        return move * ok[:, None], turn * ok[:, None]

    move, turn = movement(at(-8), x)
    earlier_move, earlier_turn = movement(at(-16), at(-8))
    context = np.c_[
        base[u],
        count[u],
        dist / 1000,
        x[u, s, 5] / 100,
        x[u, s, 7] / 4500,
        x[u, s, 8].clip(0, 30) / 30,
        x[u, s, 9:11],
        geom,
        past[u, s, 1:],
    ]
    align = np.c_[error, np.exp(-error * 4)]
    static = np.c_[context, align]
    swap = rotate(u)
    motion = np.c_[move, turn]
    variants = dict(
        base=context,
        aim=static,
        move=np.c_[static, move],
        turn=np.c_[static, turn],
        full=np.c_[static, motion],
        old=np.c_[static, earlier_move, earlier_turn],
        peer=np.c_[static, motion[swap]],
        wrong=np.c_[context, align[swap]],
    )
    tests = [
        ("aim", "base"),
        ("aim", "wrong"),
        ("move", "aim"),
        ("turn", "aim"),
        ("full", "aim"),
        ("full", "move"),
        ("full", "old"),
        ("full", "peer"),
    ]
    win = d.win.to_numpy()[r]
    sign = np.where(j < 5, 1, -1)
    direct = np.c_[base, count, sign * count, np.column_stack([total(sign[u] * a) for a in np.c_[align, motion].T])]
    if extension is not None:
        extra = (direct, rays, base) if paired else ()
        variants, tests, direct = extension(variants, x, at(-16), after, past, j, u, s, count, total, *extra)
    rows = []
    calls = []
    for split in ["teams", "maps", "strict"]:
        use, blocks = folds(d, r, len(load_forecasts()[0]), split)
        train, test = map(np.stack, zip(*blocks, strict=True))
        np.testing.assert_array_equal(test.sum(0), use)
        for tr, te in zip(train, test, strict=True):
            assert not np.isin(r[te], r[tr]).any()
        fold = test.argmax(0)
        w = train / np.bincount(r)[r]

        def value(xx, w=w, fold=fold):
            return np.vstack(
                [fit(xx, 0.998 * win + 0.001, q, w[b : b + 5], True, pen=30) for b in range(0, len(w), 5)]
            )[fold]

        def loss(p):
            return ((p - win) ** 2)[:, None]

        winners = {"direct": loss(expit((value(direct) * direct).sum(1)))}

        coeff = value(np.c_[direct, sign * outcome])
        raw = (direct * coeff[:, :-1]).sum(1)
        shift = expit(raw + sign * coeff[:, -1]) - expit(raw)
        eligible = use & ~ties & (count >= 2) & (outcome == 1)
        scores = {}
        for name, f in variants.items():
            co = np.vstack([fit(f, truth, h, w[b : b + 5, ids], True, pen=30) for b in range(0, len(w), 5)])
            rate = np.exp((f * co[fold[u]]).sum(1))
            p = rate / (1 + total(rate)[u])
            err = p - truth
            scores[name] = np.c_[total(err**2) + total(err) ** 2, total(err) ** 2, total(err * (1 - geom[:, 0])) ** 2]
            winners[name] = loss(expit(raw) + total(p) * shift)
            peak = np.zeros(len(r))
            np.maximum.at(peak, u, p)
            pick = np.full(len(r), len(u))
            np.minimum.at(pick, u[p == peak[u]], np.flatnonzero(p == peak[u]))
            correct = np.r_[truth, 0][pick] == 1
            for threshold in [0.1, 0.2, 0.4]:
                take = use & ~ties & (peak >= threshold)
                ok = take & correct

                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=threshold,
                        reads=use.sum(),
                        ties=ties[use].sum(),
                        events=outcome[use & ~ties].sum(),
                        prior=was[use & ~ties].sum(),
                        blocked=total(truth * (1 - geom[:, 0]))[use & ~ties].sum(),
                        choice=eligible.sum(),
                        top=(eligible & correct).sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        expected=peak[take].sum(),
                        half=(ok & (wait >= 0.5)).sum(),
                    )
                )
        compare(rows, d, r, use, 0, "delayed", split, scores, tests, ["player", "reply", "blocked"])
        compare(
            rows, d, r, use, 0, "price", split, winners, tests + [("full", "direct"), ("aim", "direct")], ["winner"]
        )
        print(calls[-1], flush=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"{prefix}_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
