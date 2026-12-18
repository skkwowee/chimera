"""Competing firearm and other first hits across the 50 opposing player pairs."""

import numpy as np
import torch
from competition16 import degrees
from firehit16 import builder
from firstrike16 import I, J, labels
from history16 import DEST, OUT, development, folds, load_forecasts
from social16 import peer_index


def outcomes(valid, horizon=320):
    tick = np.load(OUT / "gunlabels-local.npy")[:, I, J]
    t = np.where(valid[..., None] & (tick > 0) & (tick <= horizon), tick, 999)
    first = t.min((1, 2), keepdims=True)
    tied = (t == first) & (first < 999)
    # Share mass equally across tied pairs, then across types inside each pair.
    pooled = labels(valid, horizon)
    y = tied * pooled[:, :50, None] / tied.sum(2, keepdims=True).clip(min=1)
    np.testing.assert_allclose(y.sum(2), pooled[:, :50])
    return np.column_stack([y.reshape(len(t), 100), pooled[:, 50]]).astype("f")


def features(h):
    view = np.load(OUT / "pastview-local.npz")
    seen = view["possible"][:, :, I, J]
    smoke = view["smoke"][:, -1, I, J]
    wall = ~np.load(OUT / "sight-local.npy", mmap_mode="r")[:, -1, I, J].any(-1)
    spot = np.load(OUT / "spots-local.npy", mmap_mode="r")[:, -9:, I, J]
    fire = np.load(OUT / "fireclock-local.npz")
    shots = fire["counts"][:, :, I]
    age = fire["age"][:, I]
    recent = (age >= 0) & (age <= 16)
    hit = np.load(DEST / "contact_local.npy", mmap_mode="r")[:, -4:, I, J].any(1)
    error = degrees(h[:, -1])[:, I, J]
    aligned = np.exp(-error / 5)
    context = np.stack(
        [recent, shots[:, -1] >= 2, shots[:, :-1].any(1), hit, spot[:, :-1].any(1), seen[:, :-1].any(1)], 2
    )
    live = h[:, -1, :, 5] > 0
    peer = peer_index(live)
    shift = peer[:, I] * 5 + peer[:, J] % 5
    hidden = ~seen[:, -1] & ~spot[:, -1]

    def combine(z):
        return np.dstack(
            [
                aligned * hidden,
                aligned * smoke,
                aligned * wall,
                z * hidden[..., None] * aligned[..., None],
                z * hidden[..., None],
            ]
        ).astype("f")

    return combine(context), combine(np.take_along_axis(context, shift[..., None], 1))


def fit(x, valid, y, tr, te):
    z = x[tr]
    target = y[tr]
    mask = valid[tr]
    beta = torch.zeros((x.shape[-1], 2), device=x.device)
    beta[0] = -5
    beta.requires_grad_()
    opt = torch.optim.LBFGS([beta], max_iter=75, line_search_fn="strong_wolfe")

    def logits(z, mask):
        return torch.nn.functional.pad((z @ beta).masked_fill(~mask[..., None], -100).flatten(1), (0, 1))

    def closure():
        opt.zero_grad()
        loss = -(target * logits(z, mask).log_softmax(1)).sum() / len(tr) + 0.00005 * beta[1:].square().sum()
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        return logits(x[te], valid[te]).softmax(1).cpu().numpy()


def main(horizon=320, profile="gunrace"):
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    valid, models = builder(h, True)
    base = models["joint"]
    del models
    assert (base[..., 0] == 1).all()
    extra, peer = features(h)
    y = torch.as_tensor(outcomes(valid, horizon), device="cuda")
    mask = torch.as_tensor(valid, device="cuda")
    for split in ("teams", "maps"):
        saved = {}
        for name, v in (("split", None), ("hidden", extra), ("peer", peer)):
            if horizon == 192 and name != "hidden":
                continue
            x = torch.as_tensor(base if v is None else np.dstack([base, v]), device="cuda", dtype=torch.float32)
            p = np.full((n, 101), np.nan)
            for _, _, tr, te in folds(d, split == "maps"):
                p[te] = fit(x, mask, y, tr.copy(), te.copy())
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
            saved[name] = p
            print(split, name, flush=True)
            np.savez(OUT / f"{profile}-{split}-local.npz", **saved)


if __name__ == "__main__":
    import sys

    if "--early" in sys.argv:
        main(192, "gunearly")
    else:
        main()
