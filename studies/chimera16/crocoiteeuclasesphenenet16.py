"""Clock resets on the first death. Fit only on observed prefixes."""

import numpy as np
from crocoiteeuclaseberylgatejoint16 import OUT, SEEDS, SPLITS, fields, inputs, torch
from crocoiteeuclasefeldsparcue16 import FILE as CUE
from crocoiteeuclaseindigocal16 import order
from crocoiteeuclaseonyxedgenet16 import gpu, graph
from crocoiteeuclasespheneangle16 import FILE as ANGLE
from crocoiteeuclasespheneangle16 import links

FILE = OUT / "crocoiteeuclasesphenenet-local.npz"
MODES = ("frozen", "role", "angle", "wrong", "early", "late", "free")


def modifiers(a, mode):
    mode = mode.removeprefix("carry")
    arc = a["wrong" if mode == "wrong" else "angle"]
    one = np.ones_like(arc)
    factors = [one, arc, a["near"], a["incoming"], a["outgoing"], a.get(mode, one * 0)]
    if mode == "frozen":
        factors = [one * 0] * 6
    if mode == "role":
        factors = [one] + [one * 0] * 5
    return np.stack(factors, -1)


def pattern(mode):
    mode = mode.removeprefix("carry")
    if mode == "free":
        return np.eye(4, dtype="f")
    v = np.array([1, 0.45, 0.15, 0.05] if mode == "early" else [0.05, 0.15, 0.45, 1] if mode == "late" else [1] * 4)
    return np.outer([1, 0, 0, 0], v).astype("f")


def observed(b, a, mode):
    f, g, _, tie, normal, reply, again = graph(b)
    _, _, t, _, _ = order(b)
    n = np.arange(len(f))
    first = f.argmax(1)
    i, j, h, r, s = links()
    factors = modifiers(a, mode)[n, first]
    delta = np.zeros((len(n), 50, 12), dtype="f")
    delta[n[:, None], r[first], :6] = factors
    delta[n[:, None], s[first], 6:] = factors
    # Rows touching the first casualty are always masked.
    allow = (normal | reply | again)[first] & b["mask"].reshape(-1, 50)
    end = t[:, 0].clip(max=128).astype(int)
    gap = t[:, 1].clip(max=128).astype(int) - end

    def labels(y, d, ok):
        length = np.clip(d[:, None] / 32 - np.arange(4), 0, 1)
        hit = (np.maximum(0, d - 1) // 32)[:, None] == np.arange(4)
        return length[:, None] * ok[:, None, None], y[:, :, None] * hit[:, None] * ok[:, None, None]

    clean = (t[:, 0] > 128) | (t[:, 0] < t[:, 1])
    l1, y1 = labels(f, end, clean)
    l2, y2 = labels(g, gap, ~tie)
    if mode.startswith("carry"):
        l2, y2 = labels(g, end + gap, ~tie)
        l2 -= labels(g, end, ~tie)[0]
    return [gpu(v.astype("f")) for v in (delta, l1, y1, l2 * allow[:, :, None], y2)]


def fit(b, x, a, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    delta, l1, y1, l2, y2 = observed(b, a, mode)
    live = gpu(b["mask"].reshape(len(x), 50))
    x = gpu(x.reshape(len(x), 50, -1))
    clock = gpu(pattern(mode))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05), new(12, 4)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 2)
        z = a @ w[0] + torch.nn.functional.silu(a @ w[1]) @ w[2]
        logits = z.reshape(*idx.shape, 50, 4) - 3 - np.log(4)
        return (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(-1), -50)

    for step, idx in enumerate(draws.unbind(1)):
        z = run(idx, params)
        effect = delta[idx].flatten(1, 2) @ (params[3] @ clock)
        v = z + effect.reshape_as(z).clamp(-3, 3)
        loss = ((z.exp() * l1[idx] - y1[idx] * z).sum() + (v.exp() * l2[idx] - y2[idx] * v).sum()) / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a0, w in zip(avg, params, strict=True):
                a0 += w.detach() / 150
    out = np.zeros((len(x), 50, 4), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = run(gpu(part), avg).exp().cpu().numpy()
    out[~b["mask"].reshape(-1, 50)] = 0
    assert np.isfinite(out).all()
    return out, (avg[3] @ clock).cpu().numpy()


def train(file, modes, pulse=None):
    torch.use_deterministic_algorithms(True)
    b = inputs()
    with np.load(CUE) as f:
        x = np.concatenate([b["x"], fields(b)["self"], f["cover"]], -1)
    with np.load(ANGLE) as f:
        a = dict(f)
    if pulse is not None:
        with np.load(pulse) as f:
            a.update(dict(f))
    out = {}
    for mode in modes:
        for split in SPLITS:
            draws = [fit(b, x, a, split, mode, seed) for seed in SEEDS]
            v, w = [np.mean(xs, axis=0) for xs in zip(*draws, strict=True)]
            key = split + "_" + mode
            out[key] = v
            out[key + "_w"] = w
            print(mode, split, flush=True)
    np.savez(file, **out)


if __name__ == "__main__":
    train(FILE, MODES)
