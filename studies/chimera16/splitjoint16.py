"""Sum over all 243 combinations of defender shifts using exact pair potentials."""

from itertools import product

import numpy as np
import torch
from history16 import OUT, development, folds, load_forecasts
from social16 import peer_index
from splitrace16 import build

STATES = np.array(list(product(range(3), repeat=5)))
ACTIVE = (STATES[:, None, :] == np.array([1, 2])[None, :, None]).reshape(243, 10)
I, J = np.triu_indices(5, 1)
PAIR = np.stack(
    [
        (STATES[:, I] == 1) & (STATES[:, J] == 1),
        (STATES[:, I] == 2) & (STATES[:, J] == 2),
        (STATES[:, I] != STATES[:, J]) & (STATES[:, I] > 0) & (STATES[:, J] > 0),
    ],
    1,
).reshape(243, 30)


def targets(ix):
    data = np.load(OUT / "splitall-local.npz")
    use = np.searchsorted(ix, data["use"])
    np.testing.assert_array_equal(ix[use], data["use"])
    shift = data["shift"]
    assert not (shift[:, 0] & shift[:, 1]).any()
    y = np.full(len(ix), -1)
    y[use] = (shift[:, 0] + 2 * shift[:, 1]) @ 3 ** np.arange(4, -1, -1)
    np.testing.assert_array_equal(ACTIVE[y[use]], shift.reshape(-1, 10))
    return y


def features(h, ix, live):
    p = h[ix, -1, 5:, :3]
    v = (p - h[ix, -3, 5:, :3]) / 250
    proximity = np.exp(-np.linalg.norm(p[:, I] - p[:, J], axis=2) / 700)
    together = (v[:, I] * v[:, J]).sum(2).clip(-1, 1)
    see = np.load(OUT / "pastview-local.npz")["possible"][ix, -5:, 5:, :5].any(1)
    same = (see[:, I] & see[:, J]).any(2)
    z = np.stack([np.ones_like(proximity), proximity, together, proximity * together, same], 2)
    peer = peer_index(h[ix, -1, :, 5] > 0)[:, 5:] - 5
    lookup = np.zeros((5, 5), int)
    lookup[I, J] = lookup[J, I] = np.arange(10)
    order = lookup[peer[:, I], peer[:, J]]
    np.testing.assert_array_equal(np.sort(order, axis=1), np.broadcast_to(np.arange(10), order.shape))
    alive = live[:, I] & live[:, J]
    np.testing.assert_array_equal(np.take_along_axis(alive, order, axis=1), alive)
    return dict(
        independent=np.zeros_like(z),
        constant=z[:, :, :1],
        joint=z,
        rotated=np.take_along_axis(z, order[..., None], axis=1),
    )


def main():
    torch.set_num_threads(2)
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    ix, live, _, models = build(d, h)
    n = (ix < len(dev)).sum()
    y = targets(ix)
    assert (live[:, None, :] | ~ACTIVE[y.clip(min=0)].reshape(-1, 2, 5)).all()

    def gpu(a):
        return torch.as_tensor(a, dtype=torch.float32, device="cuda")

    unary = gpu(ACTIVE.T.copy())
    pair = gpu(PAIR.T.copy())
    offset = gpu(~np.tile(live, (1, 2))) * -100
    x = gpu(models["cue"])
    target = torch.as_tensor(y, device="cuda")

    def train(a, b, edges):
        tr = torch.as_tensor(a, device="cuda")
        te = torch.as_tensor(b, device="cuda")
        beta = torch.zeros(x.shape[2], device="cuda", requires_grad=True)
        gamma = torch.zeros(edges.shape[2], 3, device="cuda", requires_grad=True)
        opt = torch.optim.LBFGS([beta, gamma], max_iter=90, line_search_fn="strong_wolfe")

        def logits(u, v, o):
            return (u @ beta + o) @ unary + (v @ gamma).transpose(1, 2).flatten(1) @ pair

        u, v, o, t = x[tr], edges[tr], offset[tr], target[tr]

        def closure():
            opt.zero_grad()
            loss = (
                torch.nn.functional.cross_entropy(logits(u, v, o), t)
                + 0.0002 * beta.square().sum()
                + 0.0005 * gamma.square().sum()
            )
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            return logits(x[te], edges[te], offset[te]).softmax(1).cpu().numpy()

    variants = features(h, ix, live)
    for split in ("teams", "maps"):
        parts = [
            (np.flatnonzero(np.isin(ix, tr) & (y >= 0)), np.flatnonzero(np.isin(ix, te)))
            for _, _, tr, te in folds(d, split == "maps")
        ]
        pred = {}
        for key, z in variants.items():
            edges = gpu(z)
            p = np.full((n, len(STATES)), np.nan)
            for a, b in parts:
                if len(b):
                    p[b] = train(a, b, edges)
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            assert (p @ ACTIVE)[~np.tile(live[:n], (1, 2))].max() < 1e-9
            pred[key] = p
            print(split, key, flush=True)
        np.savez(OUT / f"splitjoint-{split}-local.npz", **pred)


if __name__ == "__main__":
    main()
