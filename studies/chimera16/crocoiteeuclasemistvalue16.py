"""Cross-fit how the same two-second casualty balance is priced in different situations."""

import numpy as np
from crocoiteeuclaselarchprice16 import m, spread
from crocoiteeuclasemisttilt16 import FILE as TILT
from crocoiteeuclasemisttilt16 import GALE, OUT, SPLITS, load, shift, terms

FILE = OUT / "crocoiteeuclasemistvalue-local.npz"


def table(size, loss, time, sites):
    remain = size - loss
    net = loss[..., 1] - loss[..., 0]
    ns = loss.sum(-1)
    margin = size[..., 0] - size[..., 1]
    after = margin + net
    total = size.sum(-1)
    pair = loss.min(-1)

    def design(*args):
        return np.stack(np.broadcast_arrays(net, *args)[1:], axis=-1)

    scale = (total + 1.0) ** -0.5
    low = remain.min(-1)
    factor = net * (scale - 0.35)
    change = after / np.sqrt(remain.sum(-1) + 1) - margin * scale
    reversal = np.sign(after) - np.sign(margin)
    close = (low == 0) * np.sign(after)
    alone = (low == 1) * np.sign(after) - (size.min(-1) == 1) * np.sign(margin)
    return dict(
        count=terms(size, loss, time, "count"),
        small=design(factor, change),
        side=design(net * margin / 3, net * (margin > 0), net * (margin < 0), ns * margin / 3),
        parity=design(reversal, net * (after == 0), net * (margin == 0)),
        finish=design(close, alone),
        trade=design(pair, pair * margin / 3, pair * time, pair * net),
        clock=design(net * time, ns * time),
        site=design(net * sites[..., 0], net * sites[..., 1], net * sites[..., 2]),
        direct=design(margin * scale, np.sign(margin), margin * time / 3, margin * (size.min(-1) == 1) / 3),
    )


def main():
    b, z, _, _ = load()
    size = b["alive"].reshape(-1, 2, 5).sum(2)
    lost = b["y"].any(2).reshape(-1, 2, 5).sum(2)
    grid = np.indices((6, 6)).reshape(2, -1).T
    sites = spread()
    t = b["state"][:, 0]
    y = b["win"]
    x = table(size, lost, t, sites)
    query = table(size[:, None], np.minimum(grid[None], size[:, None]), t[:, None], sites[:, None])
    obs = lost @ np.array([6, 1])
    print(t.min(), t.max(), t.mean())
    for k, v in x.items():
        np.testing.assert_allclose(query[k][np.arange(len(size)), obs], v)
    out = {}
    with np.load(TILT) as f, np.load(GALE) as g:
        for split in SPLITS:
            k = split + "_"
            pmf = f[k + "gale_counts"]
            anchor = g[k + "spread_scaled"]
            base = g[k + "spread_count"]
            direct = g[k + "spread_direct"]
            out[k + "anchor"] = anchor
            out[k + "direct"] = direct
            out[k + "base"] = base
            out[k + "quarter"] = shift(anchor, base, direct, 0.25)
            out[k + "half"] = shift(anchor, base, direct, 0.5)
            out[k + "reverse"] = shift(anchor, base, direct, -0.25)
            out[k + "sharp"] = shift(anchor, anchor, np.full_like(anchor, 0.5), 0.05)
            out[k + "soft"] = shift(anchor, anchor, np.full_like(anchor, 0.5), -0.05)
            variants = {j: [j] for j in x if j != "count"}
            variants.update(
                check=[],
                combined=["small", "side", "parity", "finish", "trade", "clock", "site"],
                matched=["direct", "small", "side", "parity", "finish", "trade", "clock", "site"],
            )
            for name, extra in variants.items():
                keys = ["count", *extra]
                feat = np.concatenate([x[j] for j in keys], axis=1)
                cases = np.concatenate([query[j] for j in keys], axis=-1)
                pred = np.zeros(len(size))
                for tr, te in zip(b[k + "tr"], b[k + "te"], strict=True):
                    xx, st = m.transform(b["state"], tr)
                    beta = m.logistic(np.c_[xx, 4 * sites[tr], 4 * feat[tr]], y[tr], penalty=120)
                    l = feat.shape[1]
                    u = np.c_[st(b["state"][te]), 4 * sites[te]] @ beta[:-l]
                    pred[te] = (pmf[te] * m.expit(u[:, None] + cases[te] @ (4 * beta[-l:]))).sum(1)
                if name == "check":
                    np.testing.assert_allclose(pred, base, atol=2e-6)
                    continue
                out[k + "add_" + name] = shift(anchor, pred, base, 1)
            print(split)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
