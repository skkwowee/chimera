"""Conditional on the most recent future gun shooter, adapt return and
repeat-kill rates. At inference the shooter's identity is a latent state."""

import numpy as np
from crocoiteeuclaseindigonet16 import DATA, OUT, RAY, SEEDS, SPLITS, design, exposure, gpu, torch

FILE = OUT / "crocoiteeuclaseindigomark-local.npz"
MODES = ("global", "role", "sham", "local", "trade", "streak")


def intervals(b, wrong):
    n = len(b["s"])
    lag = np.where(b["alive"], b["lag"], 129)
    order = np.argsort(lag, axis=1, kind="stable")
    clock = np.take_along_axis(lag, order, 1)
    idx = np.arange(n)
    victim = np.arange(10)
    shooters = 5 * (1 - victim[:, None] // 5) + np.arange(5)
    length = np.zeros((n, 10, 5, 4, 4), "f")
    label = np.zeros_like(length)
    recent = np.full(n, -1)
    start = np.zeros(n, int)
    live = b["alive"].copy()
    ties = np.any((np.diff(clock, axis=1) == 0) & (clock[:, 1:] <= 128), axis=1)
    for h in range(10):
        end = clock[:, h].clip(max=128)
        victim_now = order[:, h]
        event = clock[:, h] <= 128
        if wrong:
            # First other surviving teammate in circular slot order.
            options = (recent[:, None] // 5) * 5 + (recent[:, None] + np.arange(1, 6)) % 5
            pick = live[idx[:, None], options].argmax(1)
            mark = np.where(recent < 0, -1, options[idx, pick])
        else:
            mark = recent
        role = np.where(
            mark[:, None, None] < 0,
            0,
            np.where(mark[:, None, None] == victim[None, :, None], 2, np.where(mark[:, None, None] == shooters, 3, 1)),
        )
        ok = live[:, :, None] & live[:, shooters]
        d = ((end[:, None] - np.arange(4) * 32).clip(0, 32) - (start[:, None] - np.arange(4) * 32).clip(0, 32)) / 32
        for j in range(4):
            length[:, :, :, :, j] += ((role == j) & ok)[:, :, :, None] * d[:, None, None, :]
        if not event.any():
            break
        u = idx[event]
        i = victim_now[event]
        k = b["y"][u, i].argmax(1)
        label[u, i, k, (end[u] - 1) // 32, role[u, i, k]] = 1
        live[u, i] = False
        recent[u] = shooters[i, k]
        start = end
    expected, y = exposure(b, 4, "clock")
    np.testing.assert_array_equal(length.sum(4), expected)
    np.testing.assert_array_equal(label.sum(4), y)
    # Continuous time cannot order tied deaths. Drop those training rows only.
    print("ties", ties.sum(), flush=True)
    return length, label, ties


def fit(b, split, mode, seed, stats):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    length, event, ties = stats
    tr, te = b[split + "_tr"] & ~ties, b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    live = gpu(b["mask"])

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(52, 4), new(52, 12, 52**-0.5), new(12, 4, 0.05), new(52, 3)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.022, weight_decay=0.15, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 32)) for t in tr]))
    mask = gpu(np.array([1, mode not in ("global", "streak"), mode not in ("global", "trade")], "f"))

    def run(idx, weights, training):
        inputs = x[idx].flatten(1, 3)
        hidden = torch.nn.functional.silu(inputs @ weights[1])
        raw = inputs @ weights[0] + torch.nn.functional.dropout(hidden, 0.2, training) @ weights[2]
        delta = inputs @ weights[3] if mode == "local" else inputs[:, :, :1] @ weights[3][:, :1]
        delta = delta * mask
        shift = torch.cat([torch.zeros_like(delta[:, :, :1]), delta[:, :, :1], delta[:, :, :1] + delta[:, :, 1:]], 2)
        logits = (raw.unsqueeze(3) + shift.unsqueeze(2)).reshape(*idx.shape, 10, 5, 4, 4) - 3 - np.log(4)
        return (logits - torch.nn.functional.softplus(logits - 1)).masked_fill(~live[idx][:, :, :, :, None, None], -50)

    for step, idx in enumerate(draws.unbind(1)):
        lograte = run(idx, params, True)
        loss = (lograte.exp() * length[idx] - lograte * event[idx]).sum() / 32
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 10, 5, 4, 4), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 48, axis=1):
        out[part] = run(gpu(part), avg, False).exp().cpu().numpy()
    out[~b["mask"]] = 0
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a, np.load(RAY) as r:
        b = dict(a)
        b["x"] = design(b, r["projection"], "project")
    out = {}

    def stats(wrong):
        length, event, ties = intervals(b, wrong)
        return gpu(length), gpu(event), ties

    data = [stats(False), stats(True)]
    for split in SPLITS:
        for mode in MODES:
            out[split + "_" + mode] = np.mean(
                [fit(b, split, mode, seed, data[int(mode == "sham")]) for seed in SEEDS], axis=0
            )
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
