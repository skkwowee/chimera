"""Competing second credited pairs, conditional on all candidate first kills."""

import numpy as np
import torch
from fallpair16 import labels
from firstrike16 import I, J, design
from history16 import OUT, development, folds, load_forecasts
from social16 import peer_index


def targets(valid):
    r, e = np.where(labels(valid))
    data = np.load(OUT / "outcomes-local.npz")
    ticks = data["when"][r]
    ticks = np.where(ticks > 0, ticks, 999)
    first, second = ticks.argsort(1)[:, :2].T
    np.testing.assert_array_equal(first, J[e])
    killer = data["who"][r, second]
    hit = (
        (killer[:, None] == I)
        & (second[:, None] == J)
        & valid[r]
        & (killer[:, None] != first[:, None])
        & (ticks[np.arange(len(r)), second, None] <= 320)
    )
    return r, e, np.where(hit.any(1), hit.argmax(1), 50)


def roles():
    return np.select([I[:, None] == I, I[:, None] == J, I[:, None] // 5 == I // 5], [0, 2, 1], default=3)


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    valid, feat = design(h)
    r, e, label = targets(valid)

    def gpu(x):
        return torch.as_tensor(x, device="cuda")

    i, j = gpu(I), gpu(J)
    mask = gpu(valid)
    live = h[:, -1, :, 5] > 0
    pos = gpu(h[:, -1, :, :3]).float()
    near = torch.exp(-torch.cdist(pos, pos) / 650)
    seen = np.load(OUT / "pastview-local.npz")["possible"]
    speed = np.linalg.norm(h[:, -1, :, :2] - h[:, -2, :, :2], axis=-1) / 125
    base = gpu(
        np.dstack(
            [
                feat["direct"],
                speed[:, I],
                speed[:, J],
                seen[:, -1, I, J],
                seen[:, -1, J, I],
                seen[:, -2, I, J],
                seen[:, -2, J, I],
            ]
        ).astype("f")
    )
    grids = np.load(OUT / "pathgrid-local.npy", mmap_mode="r").mean((-1, -2), dtype="f")
    peer = peer_index(live)
    alt = peer[:, I] * 5 + peer[:, J] % 5
    role = gpu(np.eye(4, dtype="f")[roles()])

    def features(a, b, extra):
        x = base[a]
        ok = mask[a] & (j[b, None] != i) & (j[b, None] != j)
        z = [
            x,
            role[b],
            near[a[:, None], j[b, None], i][..., None],
            near[a[:, None], j[b, None], j][..., None],
            near[a[:, None], i[b, None], i][..., None],
            near[a[:, None], i[b, None], j][..., None],
        ]
        if extra is not None:
            z.append(extra[a])
        return torch.cat(z, 2), ok

    rows = gpu(r)
    edge = gpu(e)
    target = gpu(label)
    test_r, test_e = np.where(valid[:n])
    for split in ("maps", "teams"):
        for key, extra in [
            ("state", None),
            ("forward", gpu(grids[:, :, 0])),
            ("rotate", gpu(grids[np.arange(len(d))[:, None], alt, 0])),
            ("reverse", gpu(grids[:, :, 1])),
        ]:
            z, ok = features(rows, edge, extra)
            assert (ok.gather(1, target.clamp(max=49)[:, None]).squeeze(1) | (target == 50)).all()
            result = np.zeros((n, 50, 4), dtype="f")
            actual = np.full((n, 51), np.nan, dtype="f")
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(r, tr)
                beta = fit(z[train], ok[train], target[train])
                with torch.no_grad():
                    ix = np.flatnonzero(np.isin(test_r, te))
                    for start in range(0, len(ix), 8192):
                        use = ix[start : start + 8192]
                        a, b = test_r[use], test_e[use]
                        x, m = features(gpu(a), gpu(b), extra)
                        p = logits(x, m, beta).softmax(1)
                        result[a, b] = (p[:, :50, None] * role[b]).sum(1).cpu().numpy()
                    sel = np.isin(r, te)
                    actual[r[sel]] = logits(z[sel], ok[sel], beta).softmax(1).cpu().numpy()
            np.testing.assert_allclose(actual[r[r < n]].sum(1), 1, atol=1e-6)
            assert result.sum(2).max() <= 1.000001
            np.savez(OUT / f"nextpair-{split}-{key}-local.npz", prob=result, diagnostic=actual[r[r < n]])
            print(split, key, flush=True)


def logits(x, mask, beta):
    return torch.nn.functional.pad((x @ beta).masked_fill(~mask, -100), (0, 1))


def fit(z, ok, y):
    beta = torch.zeros(z.shape[-1], device=z.device)
    beta[0] = -4
    beta.requires_grad_()
    opt = torch.optim.LBFGS([beta], max_iter=70, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(logits(z, ok, beta), y) + 0.0003 * beta[1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    return beta.detach()


if __name__ == "__main__":
    main()
