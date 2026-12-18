"""Given a resolved loss, forecast the first credited opposing pair."""

import numpy as np
import torch
from firehit16 import builder
from firstrike16 import I, J, design
from history16 import OUT, development, folds, load_forecasts
from order16 import sequence
from social16 import peer_index


def labels(valid):
    data = np.load(OUT / "outcomes-local.npz")
    t = data["when"]
    first = np.where(t > 0, t, 999).argmin(1)
    killer = data["who"][np.arange(len(t)), first]
    use = np.isin(sequence(), np.arange(1, 7))
    y = (killer[:, None] == I) & (first[:, None] == J) & valid & use[:, None]
    assert y.sum(1).max() == 1
    return y


def fit(x, mask, target, tr, te):
    z = x[tr]
    ok = mask[tr]
    y = target[tr]
    beta = torch.zeros(x.shape[-1], device=x.device, requires_grad=True)
    opt = torch.optim.LBFGS([beta], max_iter=75, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        scores = (z @ beta).masked_fill(~ok, -100)
        loss = torch.nn.functional.cross_entropy(scores, y) + 0.0003 * beta.square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return (x[te] @ beta).masked_fill(~mask[te], -100).softmax(1).cpu().numpy()


def pair_inputs(d, h):
    valid, models = builder(h, True)
    rich = models["joint"]
    del models
    basic = design(h)[1]["social"]
    np.testing.assert_allclose(basic[..., :16], rich[..., :16], atol=1e-6)
    rich = rich[..., 16:]
    live = h[:, -1, :, 5] > 0
    index = peer_index(live)
    order = index[:, I] * 5 + index[:, J] % 5
    np.testing.assert_array_equal(np.take_along_axis(valid, order, 1), valid)
    side = np.broadcast_to((I < 5).astype("f"), valid.shape)
    phase = h[:, -1, 0, 13, None]
    count = live.reshape(-1, 2, 5).sum(2)
    common = np.dstack(
        [
            basic,
            side,
            side * phase,
            side * d.seconds.to_numpy()[:, None] / 100,
            side * (count[:, 0:1] - count[:, 1:2]) / 5,
        ]
    )
    return valid, common, rich, order


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    valid, common, rich, order = pair_inputs(d, h)
    y = labels(valid)
    print("eligible", y[:n].sum(), flush=True)
    mask = torch.as_tensor(valid, device="cuda")
    target = torch.as_tensor(y.argmax(1), device="cuda")
    for split in ("teams", "maps"):
        results = {}
        for key in ("basic", "actual", "rotated"):
            z = common
            if key != "basic":
                extra = rich if key == "actual" else np.take_along_axis(rich, order[..., None], 1)
                z = np.dstack([common, extra])
            x = torch.as_tensor(z, device="cuda", dtype=torch.float32)
            p = np.full((n, 50), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                tr = tr[y[tr].any(1)]
                assert not np.intersect1d(tr, te).size
                p[te] = fit(x, mask, target, tr.copy(), te.copy())
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            p[~valid[:n]] = 0
            p /= p.sum(1, keepdims=True).clip(min=1e-20)
            results[key] = p
            print(split, key, flush=True)
        np.savez(OUT / f"fallpair-{split}-local.npz", **results)


if __name__ == "__main__":
    main()
