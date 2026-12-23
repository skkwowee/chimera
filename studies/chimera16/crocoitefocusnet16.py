"""Train with one clock per timestamp, equal round weights or first reports only.
Standardization remains on all training reports for comparability."""

import numpy as np
from crocoiteracenet16 import ROOT, F, cohort, development, g, labels, sample, setup, tensor, torch, updated

FILE = ROOT / "crocoitefocusnet-weights-local.npz"


def weights(b):
    r, t = b["r"], b["t"]
    _, group, n = np.unique(r, return_inverse=True, return_counts=True)
    _, first = np.unique(np.c_[r, t], axis=0, return_index=True)
    unique = np.zeros(len(r), bool)
    unique[first] = True
    earliest = np.full(n.shape, np.inf)
    np.minimum.at(earliest, group, t)
    head = (earliest[group] == t) & unique
    assert head.sum() == len(n)
    return dict(
        equal=1 / n[group],
        clock=unique.astype(float),
        first=head.astype(float),
        root=1 / np.sqrt(n[group]),
        rows=np.ones(len(r)),
    )


def fit(x, y, tr, te, seed, mode, weight):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / (a**0.5))

    hidden, head, skip = layer(d, 32), layer(32, 15), layer(d, 15)
    params = [hidden, head, skip]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (280, 128), p=weight[h] / weight[h].sum()) for h in tr]))
    mu = tensor(np.stack([x[h].mean(0) for h in tr])[:, None])
    sd = tensor(np.stack([x[h].std(0) for h in tr])[:, None]).clamp_min(0.01)
    x = tensor(x)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c

    def prob(p):
        return torch.cat([p[:, :, :14].softmax(2), p[:, :, 14:].sigmoid()], 2)

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p = run(ix, params, True)
        label = y[ix]
        target = label % 2
        direct = F.binary_cross_entropy_with_logits(p[:, :, 14], target.float(), reduction="sum")
        if mode == "direct":
            loss = direct
        else:
            loss = F.cross_entropy(p[:, :, :14].flatten(0, 1), label.flatten(), reduction="sum")
        (loss / 128).backward()
        opt.step()
        if step >= 140:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 140)
    with torch.no_grad():
        width = te.sum(1).max()
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), width) for h in te]))
        raw = run(ids, avg, False)
        p = prob(raw).cpu().numpy()
        out = np.zeros((len(y), 15))
        for h, a in zip(te, p, strict=True):
            out[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    b, _, _, lag = setup(z)
    x = updated(d, z)[cohort(z)].astype("f")
    y = tensor(labels(d, z, b, lag))
    choices = weights(b)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for name, weight in choices.items():
            for mode in ("path", "direct"):
                p = np.mean([fit(x, y, tr, te, s, mode, weight) for s in (421, 422, 423)], 0)
                b[split + "_" + name + "_" + mode] = p[:, -1:] if mode == "direct" else p[:, :14]
                print(split, name, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
