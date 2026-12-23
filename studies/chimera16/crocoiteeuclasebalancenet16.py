"""Separate team difference, total damage and individual objectives.
Use the same samples and initialization for all loss variants."""

import numpy as np
from crocoiteeuclasechainnet16 import GRID, ROOT, F, development, g, sample, torch, transform
from crocoitephenakitescore16 import STATE

FILE = ROOT / "crocoiteeuclasebalancenet-local.npz"


def train(
    x,
    y,
    mask,
    hp,
    tr,
    te,
    mode,
    seed=7731,
    *,
    heads=None,
    edge_loss=None,
    attribution=False,
    augment=None,
    outputs=None,
):
    normalized = isinstance(mode, dict)
    if normalized:
        mode = mode["graph"]
    graph = None if isinstance(mode, (str, tuple)) else torch.as_tensor(mode, device="cuda", dtype=torch.float32)
    torch.manual_seed(seed)
    n = len(tr)
    d = x.shape[-1] + 1
    m = y.shape[-1]
    if outputs is None:
        outputs = min(3, m)
    if not 1 <= outputs <= m or (attribution and outputs != 3):
        raise ValueError("Use three outputs for attribution or select up to the target width")

    def gpu(v):
        return torch.as_tensor(v, device="cuda")

    def layer(left, right):
        return torch.nn.Parameter(torch.randn(n, left, right, device="cuda") / left**0.5)

    params = [layer(d, 24), layer(24, m), layer(d, m)]
    opt = torch.optim.AdamW(params, lr=0.012, weight_decay=0.6, fused=True)
    avg = [torch.zeros_like(v) for v in params]
    rng = np.random.default_rng(seed)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(h), (280, 20)) for h in tr]))
    prior = (
        gpu(np.stack([y[h].sum((0, 1)) / (hp[h] != 0).sum() for h in tr])[:, None, None, None])
        .clamp(0.0001, 0.9999)
        .logit()
        - 1.4
    )
    x, y, mask, hp = map(gpu, (x, y, mask, hp))

    def run(ix, weights, training):
        a, b, c = weights
        batch = x[ix]
        if augment is not None:
            batch = augment(ix, batch)
        z = batch.flatten(1, 3)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        scores = (F.dropout(F.silu(z @ a), 0.25, training) @ b + z @ c).view(n, -1, 10, 5, m)
        hazard = F.softplus(scores + prior) * mask[ix].unsqueeze(4)
        total = hazard.sum(3)
        logits = total + torch.log((-torch.expm1(-total)).clamp_min(1e-10))
        return logits, hazard

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        logits, hazard = run(ix, params, True)
        lab = y[ix]
        loss = F.binary_cross_entropy_with_logits(logits[..., :heads], lab[..., :heads], reduction="sum") / 180
        if edge_loss is not None:
            loss = loss + edge_loss(ix, hazard, logits)
        err = (logits[:, :, :, 0].sigmoid() - lab[:, :, :, 0]) * hp[ix]
        swing = err.sum(2).square().mean()
        if graph is not None:
            cross = err.unsqueeze(3) * err.unsqueeze(2)
            local = (graph[ix] * cross).sum((2, 3)).mean()
            loss = loss + n * (0.0625 * swing + 0.1875 * local) if normalized else loss + 2 * swing + 6 * local
        else:
            volume = (err[:, :, :5].sum(2) - err[:, :, 5:].sum(2)).square().mean()
            individual = err.square().sum(2).mean()
            mix = {"side": (5, 5, 0), "tilt": (8, 2, 0), "actor": (0, 0, 10), "mix": (5, 2, 3), "light": (2, 1, 1)}
            # Legacy objectives sum BCE over folds but average auxiliary loss.
            # A tuple fixes per-fold weights independent of the number of folds.
            a, b, c = (np.asarray(mode) * n).tolist() if isinstance(mode, tuple) else mix[mode]
            loss = loss + a * swing + b * volume + c * individual
        loss.backward()
        opt.step()
        if step >= 140:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 140)
    with torch.no_grad():

        def forecast(ix):
            logits, hazard = run(ix, avg, False)
            prob = logits[:, :, :, :outputs].sigmoid()
            if not attribution:
                return prob
            rate = hazard[..., :3]
            credit = rate / rate.sum(3, keepdim=True).clamp_min(1e-20)
            return torch.cat([prob, (credit * prob.unsqueeze(3)).flatten(3)], dim=3)

        out = np.zeros((*y.shape[:2], 18 if attribution else outputs), dtype=np.float32)
        ids = np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te])
        pred = np.concatenate(
            [forecast(gpu(piece)).cpu().numpy() for piece in np.array_split(ids, 1 + ids.shape[1] // 32, axis=1)],
            axis=1,
        )
        assert np.all(te.sum(0) == 1)
        for h, v in zip(te, pred, strict=True):
            out[h] = v[: h.sum()]
        assert np.isfinite(out).all()
        return out


def experiment(modes, file):
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    out = {}
    with np.load(GRID) as a, np.load(STATE) as b:
        t, u = a["t"], a["u"]
        ix = np.unique(t, return_index=True)[1]
        q, j = a["q"][ix], a["j"][ix]
        i = a["s"][q]
        np.testing.assert_array_equal(a["s"], b["s"])
        hp = (b["hp"][q, j] * np.where(np.arange(10) < 5, 1.0, -1.0) / 100).astype("f")

        x = np.zeros((len(q), 10, 5, 86), "f")
        mask = np.zeros(x.shape[:3], bool)
        y = np.zeros((len(q), 10, 10), "f")
        x[t, u] = transform(a, "full")
        mask[t, u] = a["live"]
        y[t, u] = a["y"][:, [2, 1, 0, 3, 4, 5, 6, 7, 8, 11]]
        np.testing.assert_array_equal(mask.any(2), hp != 0)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for seed in (7731, 177, 3207):
            for mode, objective in modes.items():
                out[split + "_" + mode + str(seed)] = train(x, y, mask, hp, tr[:, i], te[:, i], objective, seed)[t, u]
                print(split, seed, mode, flush=True)
    np.savez(file, **out)


if __name__ == "__main__":
    experiment({k: k for k in ("side", "tilt", "actor", "mix", "light")}, FILE)
