"""Competing response identities and delays, marginalized over possible first kills."""

import numpy as np
from competition16 import degrees
from history16 import OUT, development, folds, load_forecasts
from replyedge16 import I, J, labels
from scipy.optimize import minimize
from scipy.special import softmax


def features(h):
    state = h[:, -1]
    live = state[:, :, 5] > 0
    r, e = np.where(live[:, I] & live[:, J])
    k, v = I[e], J[e]
    j = v[:, None] // 5 * 5 + (v[:, None] + np.arange(1, 5)) % 5
    row = r[:, None]
    mask = live[row, j]
    theta = np.exp(-degrees(state) / 20)
    sight = np.load(OUT / "pastview-local.npz")["possible"][:, -1]
    gun = np.load(OUT / "readystate-local.npy")[:, -1]
    loaded = (gun[:, :, 0] >= 4) & (gun[:, :, 1] > 0) & (gun[:, :, 2] == 0)
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r").mean((4, 5), dtype="f")
    aim = theta[row, j, k[:, None]]
    near = np.exp(-np.linalg.norm(state[row, j, :3] - state[r, k, None, :3], axis=2) / 700)
    gap = np.exp(-np.linalg.norm(state[row, j, :3] - state[r, v, None, :3], axis=2) / 700)

    def expand(a):
        return np.broadcast_to(a[:, None], mask.shape)

    common = np.stack(
        [
            np.ones_like(mask),
            expand(k // 5),
            expand(mask.sum(1) / 4),
            expand(state[r, k, 5] / 100),
            expand(theta[r, k, v]),
            expand(sight[r, k, v]),
            expand(grid[r, e, 0].max(1)),
            expand(loaded[r, k]),
            state[row, j, 5] / 100,
            loaded[row, j],
            aim,
            near,
            aim * near,
            gap,
            sight[row, j, k[:, None]],
            sight[row, k[:, None], j],
        ],
        2,
    ).astype("f")

    def projected(sign):
        g = grid[row, j * 5 + k[:, None] % 5, sign]
        return np.concatenate([common, g, g * aim[..., None], g * loaded[row, j, None]], 2)

    return r, e, j, mask, dict(static=common, grid=projected(0), reverse=projected(1))


def targets(live, r, e, j, mask):
    y, trade = labels(live)
    data = np.load(OUT / "outcomes-local.npz")
    who, when = data["who"], data["when"]
    reply = trade[r, e, None] & (who[r, I[e], None] == j)
    assert not (reply & ~mask).any() and reply.sum() == trade.sum()
    early = when[r, I[e]] - when[r, J[e]] <= 64
    target = np.c_[reply & early[:, None], reply & ~early[:, None], ~reply.any(1)]
    assert (target.sum(1) == 1).all()
    return y[r, e], target


def probs(x, m, beta):
    z = (x @ beta).transpose(0, 2, 1)
    return softmax(np.c_[np.where(m[:, None], z, -100).reshape(len(x), 8), np.zeros(len(x))], axis=1)


def fit(x, m, y):
    x = x.astype(float)

    def loss(b):
        beta = b.reshape(-1, 2)
        p = probs(x, m, beta)
        residual = (p - y)[:, :8].reshape(-1, 2, 4).transpose(0, 2, 1)
        grad = x.reshape(-1, len(beta)).T @ residual.reshape(-1, 2)
        grad[1:] += 4 * beta[1:]
        return -np.log(p[y]).sum() + 2 * (beta[1:] ** 2).sum(), grad.ravel()

    result = minimize(loss, np.zeros(x.shape[-1] * 2), method="L-BFGS-B", jac=True)
    assert result.success, result.message
    return result.x.reshape(-1, 2)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, e, j, mask, x = features(h)
    first, y = targets(h[:, -1, :, 5] > 0, r, e, j, mask)
    idx = r < n
    for split in ("teams", "maps"):
        pred = {key: np.full((idx.sum(), 9), np.nan, "f") for key in x}
        for _, _, tr, te in folds(d, split == "maps"):
            if not len(te):
                continue
            a = first & np.isin(r, tr) & mask.any(1)
            b = np.flatnonzero(np.isin(r, te))
            assert not a[b].any() and (b < idx.sum()).all()
            for key, z in x.items():
                beta = fit(z[a], mask[a], y[a])
                pred[key][b] = probs(z[b], mask[b], beta)
        for p in pred.values():
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        np.savez(
            OUT / f"replyrace-{split}-local.npz",
            r=r[idx],
            e=e[idx],
            j=j[idx],
            mask=mask[idx],
            first=first[idx],
            y=y[idx],
            **pred,
        )
        print(split, flush=True)


if __name__ == "__main__":
    main()
