"""Cross conditional volume, return side and trade identity at fixed first-casualty side."""

import numpy as np
import pandas as pd
from crocoiteeuclasearcroll16 import OUT, losses, reduce, score, units
from crocoiteeuclasearcside16 import amount
from crocoiteeuclasebowprice16 import SPLITS, B, load, path, shift, table, truth
from crocoiteeuclasebowprice16 import store as bow


def parts(p):
    x = p[:, 3:].reshape(-1, 2, 4)
    total = x.sum(2)
    side = x[:, :, 0] + x[:, :, 2]
    return (
        total,
        side / total.clip(1e-15),
        x[:, :, 0] / side.clip(1e-15),
        x[:, :, 1] / (x[:, :, 1] + x[:, :, 3]).clip(1e-15),
    )


def rebuild(ref, total, ret, reply, repeat):
    other = total * ret
    same = total * (1 - ret)
    branches = np.stack([other * reply, same * repeat, other * (1 - reply), same * (1 - repeat)], 2)
    first = ref[:, 1:3] + parts(ref)[0]
    q = np.c_[ref[:, 0], first - total, branches.reshape(-1, 8)]
    assert q.min() > -1e-9
    np.testing.assert_allclose(q.sum(1), 1)
    return q


def splice(a, b):
    va, sa, ra, ka = parts(a)
    vb, sb, rb, kb = parts(b)
    np.testing.assert_allclose(rebuild(a, vb, sb, rb, kb), b, atol=1e-10)
    yield "volume", rebuild(a, vb, sa, ra, ka)
    yield "side", rebuild(a, va, sb, ra, ka)
    yield "identity", rebuild(a, va, sa, rb, kb)
    yield "volume_side", rebuild(a, vb, sb, ra, ka)
    yield "side_identity", rebuild(a, va, sb, rb, kb)
    yield "fixed_reply_share", rebuild(a, vb, sb, ra, kb)
    reply = np.minimum(va * sa * ra, vb * sb)
    yield "fixed_reply", rebuild(a, vb, sb, reply / (vb * sb).clip(1e-15), kb)
    yield "hybrid", rebuild(a, vb, sa, rb, kb)


def cost(b, base, ref, price, p, target):
    win = shift(base, (price * p).sum(1), ref, 1)
    return np.c_[
        ((p - target) ** 2).sum(1),
        (reduce(p) - reduce(target)) ** 2,
        (amount(p)[:, 1] - amount(target)[:, 1]) ** 2,
        ((price * (p - target)).sum(1)) ** 2,
        losses(b["win"], win),
    ]


END = ["law", "second", "reply", "streak", "back", "signed", "proxy", "win", "log"]


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, t, valid = truth(b)
    with np.load(path("data")) as f:
        keep = f["32_valid"] & valid
    target = np.eye(11)[label]
    groups = units(dict(r=ids), r, dict(all=keep))
    rows = []
    with np.load(bow("law")) as bank, np.load(bow("pool")) as pooled, np.load(bow("price")) as anchor:
        for split in SPLITS:
            key = split + "_"
            price = table(b, split, label, keep)
            models = {tag: bank[key + tag] @ B for tag in ("cue", "stale", "motion")}
            models.update({tag: pooled[key + tag] @ B for tag in ("shared", "partial", "late", "move")})
            for name in ("cue", "stale"):
                more = dict(splice(models[name], models["partial"]))
                vals = {
                    k: cost(b, anchor[key + "base"], anchor[key + "raw"], price, p, target)
                    for k, p in {**models, **more}.items()
                }
                for ref in (name, "partial"):
                    score(rows, d, groups, split, name, vals, END, ref)
            print(split)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecordmix.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
