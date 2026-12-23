"""Multiple-instance learning across all concurrent rivals.
Use a common per-rival function and symmetric aggregation over living slots."""

import numpy as np
from crocoiteeuclaseexitgrid16 import FILE as GRID
from crocoiteeuclaseexitgrid16 import ROOT, sample
from crocoitephenakiteroll16 import development, g, torch

F = torch.nn.functional
FILE = ROOT / "crocoiteeuclaseexitnet-local.npz"


def transform(a, mode):
    x = a["x"].copy()
    active = a["live"]
    for off in (0, 41):
        block = x[:, :, off : off + 41]
        block[:, :, :4] /= np.array([100, 100, 4500, 30])
        block[:, :, 4:8] *= 2
        block[:, :, 8:17] *= 3
        if mode == "mute":
            block[:, :, 8:17] = 0
        cues = block[:, :, 8:17].reshape(len(x), 5, 3, 3)
        if mode == "stale":
            cues[:, :, :, :2] = cues[:, :, :, 1:].copy()
        cues[:, :, :, 2] = 0
        for col, label in enumerate(("noshot", "nostep", "nohurt")):
            if mode == label:
                cues[:, :, col, :] = 0
        views = block[:, :, 17:].reshape(len(x), 5, 4, 6)
        if mode == "freeze":
            views[:] = views[:, :, :1].copy()
        if mode == "solo":
            views[:, :, :, 5] = 0
        views[:, :, :, 2] = 1 - views[:, :, :, 2] / 90
        views[:] *= np.array([2, 3, 1, 3, 4, 3])
        if mode == "wrong" and off:
            block[:, :, :17] = np.take_along_axis(block[:, :, :17], a["order"][:, :, None], axis=1)
    x[:, :, 82] -= 7
    x[:, :, 83] *= 3
    x[~active] = 0
    return x


def fit(x, y, live, tr, te, mode, seed):
    torch.manual_seed(seed)
    n = len(tr)
    d = x.shape[-1] + 1
    m = y.shape[1]

    def gpu(v):
        return torch.as_tensor(v, device="cuda")

    def layer(left, right):
        return torch.nn.Parameter(torch.randn(n, left, right, device="cuda") / left**0.5)

    params = [layer(d, 32), layer(32, m), layer(d, m)]
    opt = torch.optim.AdamW(params, lr=0.012, weight_decay=0.6, fused=True)
    avg = [torch.zeros_like(v) for v in params]
    rng = np.random.default_rng(seed)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(h), (280, 128)) for h in tr]))
    prior = gpu(np.stack([y[h].mean(0) for h in tr])[:, None]).clamp(0.0001, 0.9999).logit()
    x, lab, mask = map(gpu, (x, y, live))

    def run(ix, weights, training):
        a, b, c = weights
        z = x[ix].flatten(1, 2)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        scores = (F.dropout(F.silu(z @ a), 0.2, training) @ b + z @ c).view(n, -1, 5, m)
        valid = mask[ix].unsqueeze(3)
        peak = scores.masked_fill(~valid, -100.0).max(2).values
        if mode == "max":
            return prior + peak
        if mode == "mean":
            return prior + (scores * valid).sum(2) / valid.sum(2)
        total = (F.softplus(scores + prior[:, :, None] - 1.4) * valid).sum(2)
        return total + torch.log((-torch.expm1(-total)).clamp_min(1e-10))

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = F.binary_cross_entropy_with_logits(run(ix, params, True), lab[ix], reduction="sum")
        (loss / 128).backward()
        opt.step()
        if step >= 140:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 140)
    with torch.no_grad():
        out = np.zeros_like(y)
        ids = np.stack([np.resize(np.flatnonzero(h), te.sum(1).max()) for h in te])
        pred = np.concatenate(
            [
                run(gpu(piece), avg, False).sigmoid().cpu().numpy()
                for piece in np.array_split(ids, 1 + ids.shape[1] // 128, axis=1)
            ],
            axis=1,
        )
        assert np.all(te.sum(0) == 1)
        for h, v in zip(te, pred, strict=True):
            out[h] = v[: h.sum()]
        assert np.isfinite(out).all()
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(GRID) as a:
        out = {k: a[k] for k in ("s", "q", "j", "u", "t", "y", "overlap")}
        i = a["s"][a["q"]]
        xx = {
            k: transform(a, k)
            for k in ("full", "freeze", "wrong", "solo", "mute", "stale", "noshot", "nostep", "nohurt")
        }
        live = a["live"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*xx.items(), ("direct", xx["full"]), ("max", xx["full"]), ("mean", xx["full"])]:
            y = out["y"].copy()
            if mode == "direct":
                y[:, 3:] = 0
            out[split + "_" + mode] = fit(x, y, live, tr[:, i], te[:, i], mode, 1171)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
