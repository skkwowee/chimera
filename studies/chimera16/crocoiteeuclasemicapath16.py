"""Compare signed supervision at each half-second boundary with endpoint-only
training and an approximate survival adjustment for potential shooters."""

import numpy as np
from crocoiteeuclasejaspernet16 import compile_process, exposure, gpu
from crocoiteeuclasekyaniteshot16 import DATA, OUT, RAY, SEEDS, SPLITS, design, torch
from crocoiteeuclasemicanet16 import integrate

FILE = OUT / "crocoiteeuclasemicapath-local.npz"
MODES = ("plain", "path", "late", "early", "reverse", "discount", "survive", "quiet")


def fit(b, split, mode, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    length, y = map(gpu, exposure(b, 4, "clock"))
    live = gpu(b["mask"])
    # Each partial margin ends at a fixed bin boundary. Future labels only.
    side = y.reshape(len(x), 2, 25, 4).sum(2).cumsum(-1)
    truth = side[:, 1] - side[:, 0]
    mass = gpu(
        np.array(
            {"plain": [0, 0, 0, 1], "early": [1, 0, 0, 0], "late": [0.1, 0.2, 0.3, 0.4], "discount": [0, 0, 0, 1]}.get(
                mode, [0.25] * 4
            ),
            dtype="f",
        )
    )

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(x.shape[-1], 4), new(x.shape[-1], 12, x.shape[-1] ** -0.5), new(12, 4, 0.05)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))

    def run(idx, w):
        a = x[idx].flatten(1, 3)
        z = a @ w[0]
        z = z + torch.nn.functional.silu(a @ w[1]) @ w[2]
        logits = z.reshape(*idx.shape, 10, 5, 4) - 3 - np.log(4)
        rate = (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx].unsqueeze(4), -50)
        intensity = rate.exp()
        load = intensity.sum(3)
        if mode in ("discount", "survive"):
            # Mean-field shooter availability evaluated at the bin midpoint.
            # Reshape the two squads so rival slots line up with outgoing fire.
            alive = (-(load.cumsum(-1) - 0.5 * load)).exp()
            avail = alive.reshape(*idx.shape, 2, 5, 4).flip(2).unsqueeze(3)
            load = (intensity.reshape(*idx.shape, 2, 5, 5, 4) * avail).sum(4).reshape(*idx.shape, 10, 4)
        death = 1 - (-load.cumsum(-1)).exp()
        side = death.reshape(*idx.shape, 2, 5, 4).sum(3)
        return rate, side[:, :, 1] - side[:, :, 0]

    for step, idx in enumerate(draws.unbind(1)):
        rate, s = run(idx, params)
        m = truth[idx]
        hazard = (rate.exp() * length[idx] - rate * y[idx]).sum()
        direction = (((s - (m.flip(2) if mode == "reverse" else m)) ** 2) * mass).sum()
        loss = (direction + hazard) / 32
        if mode == "quiet":
            p = (-rate.exp().sum((2, 3)).cumsum(-1)).exp()
            q = y[idx].sum((2, 3)).cumsum(-1) == 0
            loss = loss + ((p - q.float()) ** 2).sum() / 128
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5, 4), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 64, axis=1):
        out[part] = run(gpu(part), avg)[0].exp().detach().cpu().numpy()
    out[~b["mask"]] = 0
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    call = compile_process(rosters=True)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            v = np.mean([fit(b, split, mode, seed) for seed in SEEDS], axis=0)
            out[split + "_" + mode] = integrate(call, v, b)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
