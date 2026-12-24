"""Price four coupled survival branches over the next second, before seeing a death."""

import numpy as np
from crocoiteeuclasehingeduel16 import fit
from crocoiteeuclasequiverland16 import panel, store
from crocoiteeuclasequivernet16 import SPLITS, designs
from scipy.special import expit


def paired(x, y, tr, te, h, pen):
    # h is the observed victim loss for training. Predict shooter loss under either value.
    w = fit(np.c_[x, h], y, tr, pen)[te]
    offset = w[:, 0] + (x * w[:, 1:-1]).sum(1)
    return expit(offset[:, None] + w[:, -1, None] * np.arange(2))


def prices(x, y, tr, te, s, counts, pen):
    loss = np.array([[0, 0], [1, 0], [0, 1], [1, 1]])
    balance = (loss[:, 1] - loss[:, 0])[None]
    terminal = (counts[:, None, :] == 1) * loss[None]
    fraction = loss[None] / counts[:, None, :]
    block = np.stack(
        [
            np.broadcast_to(balance, terminal.shape[:2]),
            terminal[:, :, 1] - terminal[:, :, 0],
            fraction[:, :, 1] - fraction[:, :, 0],
            np.broadcast_to(loss.sum(1), terminal.shape[:2]),
        ],
        2,
    )
    w = fit(np.c_[x, block[np.arange(len(x)), s]], y, tr, pen)[te]
    offset = w[:, 0] + (x * w[:, 1 : 1 + x.shape[1]]).sum(1)
    return expit(offset[:, None] + np.einsum("ijk,ik->ij", block, w[:, -4:]))


def main():
    b, z, d, q, base, keep, site, plant = panel()
    with np.load(store("land")) as a, np.load(store("field")) as f, np.load(store("net")) as pred:
        i = q[a["i"]]
        y = pred["y"]
        state = (y[:, 1] + 2 * y[:, 2]).astype(int)
        out = dict(state=state)
        designs0 = designs(f)
        for split in SPLITS:
            k = split + "_"
            for tag in ("roster", "range", "motion", "vision", "cover", "action", "lag", "swap", "other", "prior"):
                x = designs0[tag]
                laws = np.zeros((len(i), 4))
                value = np.zeros_like(laws)
                for lag in (0, 16, 32):
                    idx = np.flatnonzero(a["lag"] == lag)
                    tr = b[k + "tr"][:, i[idx]]
                    te = b[k + "te"][:, i[idx]].argmax(0)
                    pv = pred[k + tag][idx, 1]
                    u, v = paired(x[idx], y[idx, 2], tr, te, y[idx, 1], 85).T
                    laws[idx] = np.c_[(1 - pv) * (1 - u), pv * (1 - v), (1 - pv) * u, pv * v]
                    if tag in ("roster", "range", "cover"):
                        value[idx] = prices(x[idx], y[idx, 0], tr, te, state[idx], f["base"][idx, :2], 85)
                np.testing.assert_allclose(laws.sum(1), 1)
                out[k + tag] = laws
                if value.any():
                    out[k + tag + "_price"] = value
            print(split)
    np.savez(store("bridge"), **out)


if __name__ == "__main__":
    main()
