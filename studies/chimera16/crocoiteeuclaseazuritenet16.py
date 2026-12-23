"""Forecast the surviving candidates' sightlines and trade probabilities
conditional on every possible first kill using only the initial snapshot."""

import numpy as np
from crocoiteeuclaseazuritedata16 import FILE as DATA
from crocoiteeuclaseazuritedata16 import OUT
from crocoiteeuclaseonyxedgenet16 import SEEDS, SPLITS, gpu, inputs, torch

FILE = OUT / "crocoiteeuclaseazuritenet-local.npz"
MODES = ("direct", "static", "motion", "react", "old", "wrong", "earlier", "shuffled")


def features(d, mode):
    key = mode if mode in ("steps", "fire", "hurt", "sight", "old", "move", "turn") else "react"
    x = np.concatenate([d["fixed"], d["motion"], d[key][:, :, None]], -1)
    if mode == "static":
        x[:, :, 14:] = 0
    if mode in ("static", "motion"):
        x[:, :, -1] = 0
    if mode == "wrong":
        x = x[np.arange(len(x))[:, None], d["perm"]]
    if "extra" in d:
        x = np.concatenate([x, d["extra"]], -1)
    return x


def fit(b, d, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr = b[split + "_tr"] & d["ok"]
    te = b[split + "_te"][:, d["a"]]
    assert (te.sum(0) == 1).all()
    n = len(tr)
    x = gpu(features(d, mode))
    obs = gpu(d["obs"])
    valid = gpu(d["mask"].astype("f"))
    truth = d["earlier" if mode == "earlier" else "future"]
    if mode == "shuffled":
        truth = truth[np.arange(len(truth))[:, None], d["perm"][d["obs"]]]
    seen = gpu(truth.astype("f"))
    answer = gpu(d["answer"].astype("f"))

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.018, weight_decay=0.2, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (260, 48)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 2)
        z = a @ w[0] + torch.nn.functional.silu(a @ w[1]) @ w[2]
        s, direct, no, yes = z.reshape(*idx.shape, 5, 4).unbind(-1)
        return s - 3, direct - 3, no - 3, yes - 1

    def loss(z, y):
        return torch.nn.functional.softplus(z) - y * z

    for step, idx in enumerate(draws.unbind(1)):
        ix = obs[idx]
        s, direct, no, yes = run(ix, params)
        a = seen[idx]
        y = answer[idx]
        aux = loss(s, a) + loss(no * (1 - a) + yes * a, y)
        value = loss(direct, y) + (0 if mode == "direct" else 1) * aux
        obj = (value * valid[ix]).sum() / 48
        opt.zero_grad(set_to_none=True)
        obj.backward()
        opt.step()
        if step >= 130:
            for a0, w in zip(avg, params, strict=True):
                a0 += w.detach() / 130
    out = np.zeros((len(x), 5, 3), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 512, axis=1):
        s, direct, no, yes = run(gpu(part), avg)
        v = s.sigmoid()
        value = torch.stack([v, direct.sigmoid(), v * yes.sigmoid() + (1 - v) * no.sigmoid()], -1)
        out[part] = value.cpu().numpy()
    out[~d["mask"]] = 0
    assert np.isfinite(out).all()
    return out


def train(file, modes, augment=None):
    torch.use_deterministic_algorithms(True)
    b = inputs()
    with np.load(DATA) as f:
        d = dict(f)
    out = {}
    for mode in modes:
        if augment is not None:
            d["extra"] = augment(d, mode)
        for split in SPLITS:
            p = np.mean([fit(b, d, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode] = p if mode != "direct" else p[:, :, 1:2]
            print(mode, split, flush=True)
    np.savez(file, **out)


if __name__ == "__main__":
    train(FILE, MODES)
