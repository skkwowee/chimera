"""Shared candidate scoring within each fold. A fixed null logit allows
no eligible first gun kill or no exact subsequent return kill."""

import numpy as np
from crocoitecontestpath16 import ROOT, F, tensor, torch
from crocoitecontestscore16 import development, g, read, sample
from crocoitetriobase16 import K, V, inputs, labels

FILE = ROOT / "crocoitetrionet-edge-local.npz"


def fit(x, allowed, y, tr, te, seed, steps=190, *, separate=False):
    torch.manual_seed(seed)
    folds = len(tr)
    m = x.shape[1]
    width = x.shape[2]

    def param(d, k):
        return torch.nn.Parameter(torch.randn(folds, d, k, device="cuda") / d**0.5)

    pars = [param(width + 1, 16), param(16, 1), param(width + 1, 1)]
    avg = [torch.zeros_like(p) for p in pars]
    opt = torch.optim.AdamW(pars, lr=0.018, weight_decay=0.5, fused=True)
    rng = np.random.default_rng(seed)
    target = tensor(np.eye(m + 1, dtype="f")[y])
    data = tensor(x)
    legal = tensor(allowed.astype("f"))

    def run(ix, params, training):
        a, b, c = params
        frame = data[ix].flatten(1, 2)
        features = torch.cat([frame, torch.ones_like(frame[:, :, :1])], 2)
        raw = F.dropout(F.silu(features @ a), 0.15, training) @ b + features @ c
        logits = raw.reshape(folds, -1, m) - 2.5
        logits = logits.masked_fill(legal[ix] == 0, -1.0e5)
        return torch.cat([logits, torch.zeros_like(logits[:, :, :1])], 2)

    draws = tensor(np.stack([rng.choice(np.flatnonzero(mask), (steps, 64)) for mask in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = -(run(ix, pars, True).log_softmax(2) * target[ix]).sum() / 64
        loss.backward()
        opt.step()
        if step >= steps // 2:
            with torch.no_grad():
                for p, w in zip(avg, pars, strict=True):
                    p.add_(w / (steps - steps // 2))
    with torch.no_grad():
        out = np.empty((len(x), m + 1), "f")
        ix = tensor(np.stack([np.resize(np.flatnonzero(b), te.sum(1).max()) for b in te]))
        pred = torch.cat([run(j, avg, False).softmax(2) for j in ix.split(128, 1)], 1).cpu().numpy()
        if separate:
            return [p[: b.sum()] for p, b in zip(pred, te, strict=True)]
        assert (te.sum(0) == 1).all()
        for p, b in zip(pred, te, strict=True):
            out[b] = p[: b.sum()]
    return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    a = read()
    d = development()[0]
    b = labels(z, a)
    s = b["s"]
    live = b["live"]
    legal = live[:, K] & live[:, V]
    _, design = inputs(z, a)
    print(len(s), (b["pair"] < 50).sum(), b["trade"].sum(), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("full", "basic", "still", "mute", "solo", "damage"):
            if split != "strict" and mode in ("solo", "damage"):
                continue
            x = design(mode)
            p = fit(x, legal, b["pair"], tr[:, s], te[:, s], 812)
            b[split + "_" + mode] = p
            print(split, mode, p[:, 50].mean(), (p.argmax(1) == b["pair"]).mean(), flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
