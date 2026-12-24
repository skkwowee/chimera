"""Integrate an early nonlethal hit distribution into the next gun kill race. Development only."""

import numpy as np
import pandas as pd
from scipy.special import expit, softmax
from worldcontact16 import OUT, I, J, compare, forecast, inputs, price, read
from worldreply16 import development, fit


def align(g, i, y, lag):
    z = read()
    d = development()[0]
    with (
        np.load(OUT / "islegrid-local.npz") as f,
        np.load(OUT / "deltarole-local.npz") as t,
        np.load(OUT / "fordrole-local.npz") as q,
    ):
        use = z["live"].all(1) & (f["delay"][:, 0] <= 192)
        ids = pd.Index(t["r"]).get_indexer(z["r"][use])
        assert (ids >= 0).all()
        ids = ids[(t["x"][ids, -1, :, 5] > 0).sum(1) == 9]
        r = t["r"][ids]
        np.testing.assert_array_equal(d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r], g)
        b = t["v"][ids]
        tick = t["tick"][ids]
        row, k = np.where((b[:, None] != I) & (b[:, None] != J))
        np.testing.assert_array_equal(row, i)
        s, v = I[k], J[k]
        grid = np.full((len(q["r"]), 10, 10), -1)
        grid[q["u"], q["i"], q["j"]] = np.arange(len(q["u"]))
        ix = grid[ids[i], s, v]
        assert (ix >= 0).all()
        paths = q["paths"][ix]
        np.testing.assert_array_equal(q["kill"][ids] <= 128, y.reshape(-1, 40).any(1))
        np.testing.assert_array_equal(q["kill"][ids[i[y]]], lag[i[y]])
        np.testing.assert_array_equal(q["shooter"][ids[i[y]]], s[y])
        np.testing.assert_array_equal(q["victim"][ids[i[y]]], v[y])
    loc = np.full((len(g), 10, 10), -1)
    loc[i, s, v] = np.arange(len(i))
    rev = loc[i, v, s]
    np.testing.assert_array_equal(rev[rev], np.arange(len(i)))
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    hurt = np.zeros(len(i), bool)
    for h, id0 in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [id0, id0 + 1])
        _, stamp, a, b, gun, kind, amount = log[lo:hi].T
        dt = stamp - tick[h]
        valid = (dt > 0) & (dt < 32) & (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (gun == 1)
        cutoff = dt[valid & (kind == 1)].min(initial=32)
        hit = valid & (kind == 0) & (amount > 0) & (dt < cutoff)
        first = hit & (dt == dt[hit].min(initial=32))
        ids = np.unique(loc[h, a[first], b[first]])
        assert (ids >= 0).all()
        if len(ids) == 1:
            hurt[ids] = 1
    return hurt, rev, paths


def integrate(x, i, y, tr, test, hurt, rev, prior):
    out = np.zeros(len(i))
    design = np.c_[x, hurt, hurt[rev]]
    for start in range(0, len(tr), 6):
        block = slice(start, start + 6)
        w = fit(design, y, i, tr[block].astype(float), True, pen=20)
        for coef, mask in zip(w, test[block], strict=True):
            rows = mask[i]
            logits = (x[rows] @ coef[:-2]).reshape(-1, 40)
            base = np.pad(logits, ((0, 0), (0, 1)))
            scores = np.broadcast_to(base[:, None, :], (len(base), 41, 41)).copy()
            a = np.arange(40)
            scores[:, a, a] += coef[-2]
            scores[np.arange(len(base))[:, None], a, rev[rows].reshape(-1, 40) % 40] += coef[-1]
            p = prior[rows].reshape(-1, 40)
            mass = np.c_[p, 1 - p.sum(1)]
            assert (mass >= -1e-8).all()
            out[rows] = np.einsum("ij,ijk->ik", mass, softmax(scores, axis=2))[:, :40].ravel()
    return out


def main():
    meta, g, folds, i, role, y, models, ctx, win, _, lag = inputs()
    hurt, rev, paths = align(g, i, y, lag)
    print("early hits", hurt.sum(), flush=True)
    n = len(g)

    def group(p):
        return (role * p[:, None]).reshape(n, 40, 4).sum(1)

    def errors(p, t):
        diff = (p - t).reshape(n, 40)
        return np.c_[(diff**2).sum(1) + diff.sum(1) ** 2, (group(p) - group(t)) ** 2]

    cue = models["cue"]

    def probe(k):
        f = paths[:, k, :, 1, :]
        return np.c_[cue, f.reshape(len(i), -1), f[rev].reshape(len(i), -1)]

    bank = dict(cue=cue, forward=probe(0), reverse=probe(1))

    def opportunity(side, reverse=False):
        # Union across short motion probes, separately from opponent-to-shooter lines.
        moving = paths[:, int(reverse), :2].max((1, 2))
        if side:
            moving = np.maximum(moving, paths[:, 2:, :2, 0].max((1, 2)))
        return np.c_[cue, moving, moving[rev]]

    bank.update(short=opportunity(False), swing=opportunity(True), back=opportunity(True, True))
    rows = []
    for split, (tr, test) in folds.items():
        use = test.any(0)
        fold = test.argmax(0)
        truth = y & (lag[i] >= 32)
        hits = {}
        anypair = {}
        delayed = {}
        for name, x in bank.items():
            hit = forecast(x, hurt, i, tr, test)
            hits[name] = errors(hit, hurt)
            anypair[name] = forecast(x, y, i, tr, test)
            if name in ("cue", "forward", "swing"):
                anypair[name + "_hit"] = integrate(x, i, y, tr, test, hurt, rev, hit)
            ix = i[y]
            co = fit(x[y], truth[y].astype(float), np.arange(len(ix)), tr[:, ix].astype(float), True, pen=20)
            wait = expit(np.einsum("ij,ij->i", co[fold[i]], x))
            for key in [name, name + "_hit"]:
                if key in anypair:
                    delayed[key] = wait * anypair[key]
        direct, base, change = price(ctx, win, tr, test, group(y))
        winners = {key: ((base + (change * group(p)).sum(1) - win) ** 2)[:, None] for key, p in anypair.items()}
        winners["direct"] = ((direct - win) ** 2)[:, None]
        tests = [
            ("forward", "cue"),
            ("forward", "reverse"),
            ("short", "cue"),
            ("swing", "short"),
            ("swing", "cue"),
            ("swing", "back"),
        ]
        names = ["race", "repeat", "teammate", "trade", "other"]
        compare(rows, meta, g, use, 31, "damage", split, hits, tests, ["race", "opener", "ally", "on_opener", "other"])
        tests += [
            ("swing_hit", "swing"),
            ("swing_hit", "cue"),
            ("cue_hit", "cue"),
            ("forward_hit", "forward"),
            ("forward_hit", "cue"),
        ]
        for lead, pred, target in [(1, anypair, y), (32, delayed, truth)]:
            compare(
                rows, meta, g, use, lead, "kill", split, {k: errors(p, target) for k, p in pred.items()}, tests, names
            )
        compare(
            rows,
            meta,
            g,
            use,
            128,
            "winner",
            split,
            winners,
            tests + [("forward_hit", "direct"), ("swing", "direct")],
            ["win"],
        )
        print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldpath16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
