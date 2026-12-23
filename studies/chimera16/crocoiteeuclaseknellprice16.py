"""State-specific training prices for hypothetical first and second gun losses."""

import numpy as np
from crocoiteeuclaseembersequence16 import truth
from crocoiteeuclasefoamroster16 import ledger, markers, sets
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasejoltwin16 import OUT, SIDE, SPLITS, drift, load, load_data
from scipy.special import expit


def store(k):
    return OUT / ("crocoiteeuclaseknell" + k + "-local.npz")


A = np.array([0, 1, 0, 1, 2, 1, 2, 1, 0, 1, 0])
B = A + SIDE


def design(b, z, s, flags, c):
    count = ledger(b, z)
    i, j, x, _ = markers(b, z, c, 192, count)
    shape = next(v for k, v in sets(b, z, c, 192, count) if k == "shape")

    def total(v):
        a = np.zeros((len(s), 10))
        a[i, j] = v
        return a.reshape(-1, 2, 5).sum(2)

    n = total(1)
    hp = total(x[:, 3]) / n.clip(1)
    gear = total(x[:, 4]) / n.clip(1)
    base = np.c_[s, shape]
    loss = np.stack([A, B])
    assert np.all(loss.sum(0) == np.r_[0, 1, 1, np.full(8, 2)])

    def diff(v):
        return v[:, 1] * 1.0 - v[:, 0]

    def lost(v):
        return diff(loss[None, :, :] * v[:, :, None])

    net = np.broadcast_to(SIDE, (len(s), 11))
    count2 = np.broadcast_to(A + B, net.shape)

    def block(*a):
        return np.stack(a, 2).astype(float)

    depth = block(lost(1 / n.clip(1)), lost(n == 1), lost(n == 2), diff((n[:, :, None] == loss) & (loss > 0)))
    equip = block(lost(gear), lost(hp), lost(gear * hp), count2 * diff(gear)[:, None], count2 * diff(hp)[:, None])
    trend = block(
        count2,
        count2 * diff(n)[:, None],
        net * (n.sum(1) <= 4)[:, None],
        np.broadcast_to(np.isin(np.arange(11), [3, 7]), net.shape),
    )
    action = np.c_[flags, flags * diff(n)[:, None], flags * diff(gear)[:, None], flags * (n.sum(1) <= 4)[:, None]]
    yield "direct", np.c_[base, flags], None
    yield "cross", np.c_[base, action], None
    for name, v in (
        ("flat", []),
        ("depth", [depth]),
        ("gear", [equip]),
        ("joint", [depth, equip, trend]),
        ("plus", [depth, equip, trend]),
    ):
        yield name, np.c_[base, action] if name == "plus" else base, np.concatenate([block(net), *v], 2)


def main():
    b, z, _, _ = load()
    f, designs = load_data()
    with np.load(drift("clock")) as a:
        c = dict(a)
    actual = truth(f).argmax(1)
    valid = f["keep"]
    print("mismatch", ((SIDE[actual] != c["192_net"][:, 1]) & valid).sum())
    out = {}
    for name, x, field in design(b, z, *designs["flags"], c):
        for tag in [name, "full"] if name == "flat" else [name]:
            inputs = (
                x
                if field is None
                else np.c_[x, c["192_net"][:, 1] if tag == "full" else field[np.arange(len(x)), actual]]
            )
            for split in SPLITS:
                tr = b[split + "_tr"] & valid
                w = fit(inputs, b["win"], tr, 120)[b[split + "_te"].argmax(0)]
                q = w[:, 0] + (x * w[:, 1 : x.shape[1] + 1]).sum(1)
                if field is not None:
                    q = q[:, None] + (field * w[:, None, 1 + x.shape[1] :]).sum(2)
                out[split + "_" + tag] = expit(q)
            print(tag)
    np.savez(store("price"), **out)


if __name__ == "__main__":
    main()
