"""First teammate to damage the attacker after injury. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit
from worlddamagerescue16 import rotate
from worldinjuryangles16 import OUT, compare, fit, folds, load_forecasts, panel, responses


def events(z, wait, end=-1):
    assert end in (-1, 0)
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    y = np.zeros((len(wait), 10))
    past = np.zeros((len(wait), 10, 3))
    for h, (r, t, i, j) in enumerate(zip(z["r"], z["t"], z["i"], z["j"], strict=True)):
        lo, hi = np.searchsorted(log[:, 0], [r, r + 1])
        _, stamp, a, b, gun, kind, hp = log[lo:hi].T
        dt = stamp - t
        hit = (kind == 0) & (gun == 1) & (hp > 0) & (a >= 0) & (b == i)
        if wait[h]:
            y[h, a[hit & (dt == wait[h] * 64) & (a // 5 == j // 5) & (a != j)]] = 1
        recent = (dt <= end) & (dt > end - 32)
        past[h, a[recent & (kind == 2) & (gun == 1) & (a >= 0)], 0] = 1
        past[h, a[recent & hit], 1] = 1
        past[h, a[recent & (kind == 3) & (a >= 0)], 2] = 1
    return y, past


def main():
    z, d, bank, x, after, line, aim, old, earlier, _ = panel()
    r, i, j = z["r"], z["i"], z["j"]
    q = np.arange(len(r))
    wait = responses(z)
    y, past = events(z, wait)
    slot = np.arange(10)
    live = (after[:, :, 5] > 0) & (slot // 5 == j[:, None] // 5) & (slot != j[:, None])
    assert not (y.astype(bool) & ~live).any()
    u, s = np.where(live)
    ids, h = np.unique(u, return_inverse=True)

    def total(a):
        return np.bincount(u, a, minlength=len(r))

    count = live.sum(1)
    ties = y.sum(1) > 1
    truth = y[u, s] / y.sum(1)[u].clip(1)
    np.testing.assert_allclose(total(truth), wait > 0)
    fired = past[u, s, 0]
    base = bank["current"]

    def view(l, a):
        return np.c_[l[u, s, i[u]], a[u, s, i[u]], l[u, i[u], s], a[u, i[u], s]]

    geom = view(line, aim)
    dist = np.linalg.norm(x[u, s, :3] - x[u, i[u], :3], axis=1)
    context = np.c_[
        base[u], dist / 1000, x[u, s, 5] / 100, x[u, s, 7] / 4500, x[u, s, 8].clip(0, 30) / 30, x[u, s, 9:11]
    ]
    swap = rotate(u)
    cues = past[u, s]
    variants = dict(
        local=context,
        angle=np.c_[context, geom],
        old=np.c_[context, view(old, earlier)],
        wrong=np.c_[context, geom[swap]],
        fire=np.c_[context, geom, cues[:, :2]],
        full=np.c_[context, geom, cues],
        peer=np.c_[context, geom, cues[swap]],
    )
    tests = [
        ("angle", "local"),
        ("angle", "old"),
        ("angle", "wrong"),
        ("fire", "angle"),
        ("full", "fire"),
        ("full", "peer"),
        ("full", "angle"),
    ]
    win = d.win.to_numpy()[r]
    sign = np.where(j < 5, 1, -1)
    status = np.c_[1 - fired, fired]
    direct = np.c_[
        base,
        sign * count,
        np.column_stack([total(sign[u] * a * b) for a in cues.T for b in (np.ones(len(u)), geom[:, 1])]),
    ]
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

        def price(flags):
            f = sign[u, None] * flags
            obs = np.column_stack([total(a * truth) for a in f.T])
            coeff = value(np.c_[direct, obs])
            raw = (direct * coeff[:, : direct.shape[1]]).sum(1)
            shift = expit(raw[u] + (coeff[u, direct.shape[1] :] * f).sum(1)) - expit(raw[u])
            return lambda prob: loss(expit(raw) + total(prob * shift))

        simple = price(np.ones((len(u), 1)))
        role = price(status)
        scores = {}
        eligible = use & ~ties & (count >= 2) & (wait > 0)
        for name, f in variants.items():
            co = np.vstack([fit(f, truth, h, w[b : b + 5, ids], True, pen=30) for b in range(0, len(w), 5)])
            rate = np.exp((f * co[fold[u]]).sum(1))
            p = rate / (1 + total(rate)[u])
            err = p - truth
            scores[name] = np.c_[
                total(err**2) + total(err) ** 2, total(err) ** 2, total(err * (1 - fired)) ** 2, total(err * fired) ** 2
            ]
            winners[name] = role(p)
            if name == "full":
                winners["any"] = simple(p)
            peak = np.zeros(len(r))
            np.maximum.at(peak, u, p)
            pick = np.full(len(r), len(u))
            np.minimum.at(pick, u[p == peak[u]], np.flatnonzero(p == peak[u]))
            correct = np.r_[truth, 0][pick] == 1
            for threshold in [0.2, 0.4, 0.6]:
                take = use & ~ties & (peak >= threshold)
                ok = take & correct
                calls.append(
                    dict(
                        split=split,
                        model=name,
                        threshold=threshold,
                        reads=use.sum(),
                        ties=ties[use].sum(),
                        events=(use & (wait > 0)).sum(),
                        choice=eligible.sum(),
                        top=(eligible & correct).sum(),
                        calls=take.sum(),
                        correct=ok.sum(),
                        false=(take & ~ok).sum(),
                        expected=peak[take].sum(),
                        half=(ok & (wait >= 0.5)).sum(),
                        quiet=total(truth * (1 - fired))[use & ~ties].sum(),
                        earlyQuiet=total(truth * (1 - fired))[use & ~ties & (wait <= 0.125)].sum(),
                        earlyFire=total(truth * fired)[use & ~ties & (wait <= 0.125)].sum(),
                    )
                )
        compare(rows, d, r, use, 0, "responder", split, scores, tests, ["player", "reply", "quiet", "active"])
        compare(
            rows,
            d,
            r,
            use,
            0,
            "price",
            split,
            winners,
            tests + [("full", "direct"), ("any", "direct"), ("full", "any")],
            ["winner"],
        )
        print(calls[-1], flush=True)
    for key, items in [("scores", rows), ("calls", calls)]:
        pd.DataFrame(items).to_csv(OUT / f"worldinjuryresponder16_{key}.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
