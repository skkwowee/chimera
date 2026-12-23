"""Win odds as a function of how many players remain on each side,
integrating exact joint death counts. Compare nonlinear endgame prices
with identical pre-kill context and a direct context-only fit."""

import numpy as np
from crocoiteeuclaselapisvalue16 import BITS, BOARD, MASK, OUT, SPLITS, load, m

FILE = OUT / "crocoiteeuclaselapisisolate-local.npz"


def terms(size, lost, t, mode):
    current = size - lost
    a, c = current[..., 0], current[..., 1]
    total = a + c
    lead = c - a
    delta = lost[..., 1] - lost[..., 0]
    scale = (total + 1) ** -0.5
    before = (size[..., 1] - size[..., 0]) * (size.sum(-1) + 1) ** -0.5
    parts = [delta]
    if mode in ("late", "all"):
        parts.extend([lead * scale - before, delta * t])
    if mode in ("survive", "all"):
        parts.extend([np.sign(lead) * (np.minimum(a, c) == 0), np.sign(lead) * (np.minimum(a, c) == 1)])
    if mode in ("balance", "all", "direct"):
        parts.extend([lead * scale, np.sign(lead), lead * t])
    if mode in ("count", "volume"):
        parts.append(lost.sum(-1))
    if mode in ("count", "multiple"):
        parts.append(delta * (lost.sum(-1) > 1))
    if mode == "pair":
        parts.append(np.minimum(lost[..., 0], lost[..., 1]))
    if mode == "magnitude":
        parts.append(np.abs(delta))
    if mode == "triple":
        parts.append(delta * (lost.sum(-1) >= 3))
    if mode == "double":
        parts.append(delta * (np.abs(delta) >= 2))
    return np.stack(parts, -1)


def main():
    b, z, d, _ = load()
    size = b["alive"].reshape(-1, 2, 5).sum(-1)
    lost = b["y"].any(2).reshape(-1, 2, 5).sum(-1)
    grid = np.indices((6, 6)).reshape(2, -1).T
    group = BITS.reshape(-1, 2, 5).sum(-1).astype(int) @ np.array([6, 1])
    y = b["win"]
    t = b["state"][:, 0]
    out = {}
    with np.load(MASK) as f, np.load(BOARD) as board:
        for split in SPLITS:
            key = split + "_"
            pmf = {name: f[key + name] @ np.eye(36)[group] for name in ["zero", "shot"]}
            for mode in ("base", "count", "volume", "multiple", "pair", "magnitude", "triple", "double"):
                label = terms(size, lost * int(mode != "direct"), t, mode)
                query = terms(
                    size[:, None], np.minimum(grid[None], size[:, None]) * int(mode != "direct"), t[:, None], mode
                )
                price = np.zeros((len(size), 36))
                for tr, te in zip(b[key + "tr"], b[key + "te"], strict=True):
                    xx, st = m.transform(b["state"], tr)
                    coef = m.logistic(np.c_[xx, 4 * label[tr]], y[tr], penalty=120)
                    price[te] = m.expit(
                        (st(b["state"][te]) @ coef[: xx.shape[1]])[:, None] + query[te] @ (4 * coef[xx.shape[1] :])
                    )
                if mode == "base":
                    valid = (grid[None] <= size[:, None]).all(-1)
                    expected = board[key + "base_table"][:, 5 + grid[:, 1] - grid[:, 0]]
                    np.testing.assert_allclose(price[valid], expected[valid], atol=1e-9)
                for name, v in pmf.items():
                    out[key + mode + "_" + name] = (price * v).sum(1)
                out[key + mode + "_price"] = price
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
