"""How far does the first two-second duel signal persist? Development only."""

import numpy as np
import pandas as pd
from worldduel16 import OUT, align, compare, design, development, forecast, inputs, price

HORIZONS = [2, 5, 10, 20]


def clocks(ids):
    _, _, tick, r = ids
    d, h, _, _ = development()
    score = h[r, -1][:, [0, 5], 9]
    np.testing.assert_array_equal(score.sum(1), d["round"].to_numpy()[r] - 1)
    key = d.assign(idx=np.arange(len(d))).groupby(["series", "demo", "round"]).idx.transform("min").to_numpy()[r]
    with np.load(OUT / "popfire-local.npz") as f:
        log = f["events"]
    net = np.zeros((len(tick), len(HORIZONS)))
    for j, id0 in enumerate(key):
        lo, hi = np.searchsorted(log[:, 0], [id0, id0 + 1])
        _, stamp, _, b, _, kind, _ = log[lo:hi].T
        dt = stamp - tick[j]
        take = (kind == 1) & (dt > 0) & (b >= 0)
        sign = np.where(b[take] < 5, -1, 1)
        net[j] = sign @ (dt[take, None] <= 64 * np.array(HORIZONS))
    return net, (score[:, 0] - score[:, 1]) / 8


def ridge(tr, x, y):
    count = tr.sum(1, keepdims=True)
    mean = tr @ x / count
    var = (tr @ x**2 / count - mean**2).clip(min=0.0025)
    var[:, 0] = 0
    gram = np.einsum("ki,ij,il->kjl", tr, x, x, optimize=True)
    rhs = np.einsum("ki,ij,il->kjl", tr, x, y, optimize=True)
    return np.linalg.solve(gram + 30 * var[:, :, None] * np.eye(x.shape[1]), rhs)


def main():
    meta, g, folds, i, _, y, models, ctx, win, _, lag = inputs()
    _, rev, paths = align(g, i, y, lag)
    ids, bank = design(g, i, rev, paths, models)
    n = len(g)
    net, score = clocks(ids)
    pos = ids[0] < 5

    def group(p):
        return np.c_[np.bincount(i, p * pos, minlength=n), np.bincount(i, p * ~pos, minlength=n)]

    actual = group(y)
    sign = actual[:, 0] - actual[:, 1]
    # Give a stronger direct baseline short projected sight lines and opening cues.
    z = bank["pair"]
    f = np.c_[z[:, -4], z[:, -3], models["aim"][:, -4], z[:, -12:-8]]

    def pool(which):
        return f[which].reshape(n, 20, -1).max(1)

    rich = np.c_[ctx, score, pool(pos) - pool(~pos)]
    rows = []
    for split, (tr, test) in folds.items():
        use = test.any(0)
        fold = test.argmax(0)
        pred = group(forecast(bank["pair"], y, i, tr, test))
        signed = pred[:, 0] - pred[:, 1]
        scores = {}
        winners = {}
        for name, x in [("context", ctx), ("score", np.c_[ctx, score]), ("rich", rich)]:
            direct, base, change = price(x, win, tr, test, actual)
            merged = base + (change * pred).sum(1)
            even = base + change.mean(1) * pred.sum(1)
            flipped = base + (change * pred[:, ::-1]).sum(1)
            prior = base + (change * (tr.astype(float) @ actual / tr.sum(1, keepdims=True))[fold]).sum(1)
            for k, p in dict(direct=direct, merged=merged, even=even, flipped=flipped, prior=prior).items():
                winners[name + "_" + k] = ((p - win) ** 2)[:, None]
            co = ridge(tr.astype(float), x, np.c_[net, sign])
            est = np.einsum("ij,ijk->ik", x, co[fold])
            residual = signed - est[:, -1]
            for k, adjust in dict(
                direct=0, plus=residual[:, None], flip=(-signed - est[:, -1])[:, None], half=0.5 * residual[:, None]
            ).items():
                scores[name + "_" + k] = (est[:, :-1] + adjust - net) ** 2
            # Estimate how much net balance tends to persist after accounting for context.
            cs = ridge(tr.astype(float), np.c_[x, sign], net)
            cond = np.einsum("ij,ijk->ik", np.c_[x, signed], cs[fold])
            scores[name + "_conditional"] = (cond - net) ** 2
        scores["raw"] = (signed[:, None] - net) ** 2
        scores["zero"] = net**2
        tests = [
            ("raw", "zero"),
            ("score_direct", "context_direct"),
            ("score_plus", "score_flip"),
            ("score_conditional", "raw"),
            ("score_conditional", "rich_direct"),
            ("rich_direct", "score_direct"),
        ]
        tests += [
            (a + "_" + k, a + "_direct") for a in ["score", "context", "rich"] for k in ["plus", "half", "conditional"]
        ]
        compare(rows, meta, g, use, 128, "balance", split, scores, tests, [f"net_{k}s" for k in HORIZONS])
        tests = [
            ("score_direct", "context_direct"),
            ("score_merged", "context_merged"),
            ("score_merged", "rich_direct"),
            ("rich_direct", "score_direct"),
        ]
        tests += [
            (a + "_merged", a + "_" + k)
            for a in ["score", "context", "rich"]
            for k in ["direct", "flipped", "even", "prior"]
        ]
        compare(rows, meta, g, use, 128, "winner", split, winners, tests, ["win"])
        print(split, flush=True)
    frame = pd.DataFrame(rows)
    ref = pd.read_csv(OUT / "worldduel16.csv")
    for split in folds:
        a = frame[(frame.split == split) & (frame.design == "raw_vs_zero") & (frame.endpoint == "net_2s")]
        b = ref[(ref.split == split) & (ref.design == "raw_vs_victim_base")]
        np.testing.assert_allclose(a.one.item(), b.one.item(), atol=1e-6)
    frame.to_csv(OUT / "worldhorizon16.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
