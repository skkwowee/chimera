"""Train conditional win prices on observed gun casualties. At prediction
time integrate over all feasible death masks from the held-out roster law."""

import numpy as np
from crocoitecontestvalue16 import m
from crocoiteeuclasejaspercue16 import rotate
from crocoiteeuclaselapismask16 import BITS, OUT, SIDE, SPLITS
from crocoiteeuclaselapismask16 import FILE as MASK
from crocoiteeuclaselapisscore16 import BOARD, load

FILE = OUT / "crocoiteeuclaselapisvalue-local.npz"


def features(b, z):
    x = z["x"][b["s"], 4]
    live = b["alive"]
    idx = np.arange(len(x))[:, None]

    def center(v):
        u = (v * live).reshape(-1, 2, 5).sum(-1) / live.reshape(-1, 2, 5).sum(-1)
        return v - np.repeat(u, 5, axis=1)

    hp = center(x[:, :, 5] / 100)
    gear = center(x[:, :, 7] / 4500)
    armor = center(x[:, :, 6] / 100)
    killer = center(np.arange(10) == b["killer"][:, None])
    reach = center((b["x"][..., 8] * b["mask"]).max(2))
    perm = rotate(live)
    stack = np.stack([hp, gear, armor], 2)
    return dict(
        base=stack[:, :, :0],
        hp=hp[..., None],
        gear=gear[..., None],
        kit=stack,
        wrong=stack[idx, perm],
        killer=killer[..., None],
        reach=reach[..., None],
        all=np.dstack([stack, killer, reach]),
    )


def price(b, split, feature):
    y = b["win"]
    lost = b["y"].any(2)
    value = np.concatenate([np.ones((*lost.shape, 1)), feature], 2) * SIDE[None, :, None]
    train_label = (lost[:, :, None] * value).sum(1)
    result = np.zeros((len(y), 11))
    for tr, te in zip(b[split + "_tr"], b[split + "_te"], strict=True):
        xx, st = m.transform(b["state"], tr)
        beta = m.logistic(np.c_[xx, 4 * train_label[tr]], y[tr], penalty=120)
        result[te, 0] = st(b["state"][te]) @ beta[: xx.shape[1]]
        result[te, 1:] = value[te] @ (4 * beta[xx.shape[1] :])
    return result


def main():
    b, z, d, _ = load()
    out = {}
    features0 = features(b, z)
    with np.load(MASK) as f, np.load(BOARD) as c:
        for split in SPLITS:
            key = split + "_"
            laws = {k: f[key + k] for k in ["shot", "zero"]}
            for name, feat in features0.items():
                r = price(b, split, feat)
                out[key + name + "_coef"] = r
                probs = m.expit(r[:, :1] + r[:, 1:] @ BITS.T)
                for k, dist in laws.items():
                    p = np.einsum("ij,ij->i", dist, probs)
                    if name == "base":
                        board = c[key + "base_table"]
                        np.testing.assert_allclose(probs, board[:, (BITS @ SIDE).astype(int) + 5], atol=1e-8)
                    out[key + name + "_" + k] = p
                print(split, name, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
