"""Transfer counterfire from all eligible preplant clocks to opening calls.
Split on full rounds before restricting training to any subset."""

import numpy as np
from crocoitemapsitenet16 import cohort
from crocoitepivothelp16 import (
    ROOT,
    at,
    development,
    events,
    fit,
    g,
    opening,
    prepare,
    refresh,
    responses,
    sample,
    tensor,
    torch,
)
from crocoitepulseally16 import prepare as context

FILE = ROOT / "crocoitepivottransfer-practice-local.npz"


def build(z):
    b, r, u, make = prepare(z)
    q, _ = opening(z)
    arms, masks, _ = context(z)
    a = at(z, 16)
    h = cohort(z)
    w, i = np.where(masks["all"])
    valid = h[w]
    w, i = w[valid], i[valid]
    xx = {k: v[valid] for k, v in arms.items()}
    screen = refresh(z)[w, 1, i, z["i"][w], 0]
    near = np.linalg.norm(a[w, i, :3] - a[w, z["j"][w], :3], axis=1) <= 1000
    hidden = near & ~screen
    end = np.minimum(np.minimum(z["remaining"], 256), z["plant"] - z["t"] - 1).astype(int)
    keys = (100 * z["r"][:, None].astype(np.int64) + 10 * np.arange(10) + z["i"][:, None]) * 10**7 + z["t"][:, None]
    y = (events(z)("pair", 16, end[:, None], keys)[w, i] > 0).astype(int)
    index = np.full(masks["all"].shape, -1)
    index[w, i] = np.arange(len(i))
    take = index[q[r], u]
    assert (take >= 0).all() and hidden[take].all()
    np.testing.assert_array_equal(y[take], np.isfinite(responses(z, b, r, u)[0]))
    origin = np.zeros(len(i), bool)
    origin[take] = True
    return b, r, u, xx, w, y, take, dict(all=hidden | ~hidden, hidden=hidden, opening=origin)


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, r, u, xx, w, y, take, masks = build(z)
    print({k: (v.sum(), y[v].sum()) for k, v in masks.items()}, flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "wrong", "sequence", "still", "stale", "mute", "noshot", "blind", "hidden", "opening"):
            if split != "strict" and mode in ("still", "mute", "noshot", "blind"):
                continue
            x = xx.get(mode, xx["full"]).astype("f")
            train = tr[:, w] & masks.get(mode, masks["all"])
            p = np.mean([fit(x, tensor(y), train, te[:, w], s, "direct")[take, 4] for s in (321, 322, 323)], 0)
            b[split + "_" + mode] = p
            print(split, mode, np.mean((p - y[take]) ** 2), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
