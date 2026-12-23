"""Exact joint distribution on ten death indicators at two seconds.
Normalize by enumeration. A live actor can have one gun-death outcome.
Pair energies distinguish duel exposure from shared opponents."""

import numpy as np
from crocoiteeuclaseflankdata16 import rotate
from crocoiteeuclasegarnetnet16 import DATA, ROOT, SEEDS, SIDE, SPLITS, gpu, torch

FILE = ROOT / "crocoiteeuclasegarnetfield-local.npz"
MODES = ("solo", "field", "sham")
I, J = np.triu_indices(10, 1)


def states():
    y = ((np.arange(1024)[:, None] >> np.arange(10)) & 1).astype("f")
    design = np.c_[y, y[:, I] * y[:, J]]
    margin = np.eye(11, dtype="f")[(y @ SIDE + 5).astype(int)]
    return design, margin


def edges(b, shuffle):
    x = b["x"]
    live = b["alive"]

    def square(value):
        a = np.zeros((len(x), 10, 10), dtype="f")
        i = np.arange(10)
        v = (1 - i[:, None] // 5) * 5 + np.arange(5)
        a[:, i[:, None], v] = value * b["mask"]
        return a

    # Matrices point from a possible victim to a possible shooter.
    near = square(x[:, :, :, 11])
    focus = square(x[:, :, :, 9])
    aim = square(x[:, :, :, 13])
    line = square(x[:, :, :, 10])

    def sym(a):
        return (a + a.transpose(0, 2, 1)) * 0.5

    def common(a):
        return a @ a.transpose(0, 2, 1)

    same = np.broadcast_to((SIDE[:, None] == SIDE).astype("f"), near.shape)
    features = np.stack(
        [same, 1 - same, sym(near), sym(focus), sym(aim), sym(line), common(near), common(focus), common(aim)], 3
    )
    if shuffle:
        order = rotate(live)
        features = features[np.arange(len(live))[:, None, None], order[:, :, None], order[:, None, :]]
    return features[:, I, J]


def fit(b, split, seed, features):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    tr, te = b[split + "_tr"], b[split + "_te"]
    n = len(tr)
    x = gpu(b["x"])
    y = gpu(b["y"].astype("f"))
    ok = gpu(b["mask"])
    edge = gpu(features)
    design, margin = map(gpu, states())

    def new(k, h, factor=0.0):
        return torch.nn.Parameter(torch.randn(n, k, h, device="cuda") * factor)

    params = [new(40, 1), new(40, 12, 40**-0.5), new(12, 1, 0.05), new(features.shape[-1], 1)]
    avg = [torch.zeros_like(w) for w in params]
    opt = torch.optim.AdamW(params, lr=0.024, weight_decay=0.12, fused=True)
    draws = gpu(np.stack([rng.choice(np.flatnonzero(t), (300, 24)) for t in tr]))

    def run(idx, weights, training):
        inputs = x[idx].flatten(1, 3)
        hidden = torch.nn.functional.silu(inputs @ weights[1])
        raw = inputs @ weights[0] + torch.nn.functional.dropout(hidden, 0.2, training) @ weights[2]
        logits = (raw.reshape(*idx.shape, 10, 5) - 3).masked_fill(~ok[idx], -50)
        unary = logits.logsumexp(3)
        pair = (edge[idx].flatten(1, 2) @ weights[3]).reshape(*idx.shape, 45)
        energy = torch.cat([unary, pair], 2) @ design.T
        return logits, unary, energy

    truth = gpu(b["y"].any(2).astype(np.int64) @ (1 << np.arange(10)))
    for step, idx in enumerate(draws.unbind(1)):
        logits, unary, energy = run(idx, params, True)
        joint = energy.logsumexp(2) - energy.gather(2, truth[idx].unsqueeze(2)).squeeze(2)
        cause = ((logits - unary.unsqueeze(3)) * y[idx]).sum((2, 3))
        loss = (joint - cause).sum() / 24
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step >= 150:
            for a, w in zip(avg, params, strict=True):
                a += w.detach() / 150
    out = np.zeros((len(x), 66), dtype="f")
    ids = np.stack([np.resize(np.flatnonzero(k), te.sum(1).max()) for k in te])
    for part in np.array_split(ids, 1 + ids.shape[1] // 32, axis=1):
        _, _, energy = run(gpu(part), avg, False)
        prob = energy.softmax(2)
        out[part] = (prob @ torch.cat([design, margin], 1)).cpu().numpy()
    assert np.isfinite(out).all()
    return out


def main():
    torch.use_deterministic_algorithms(True)
    with np.load(DATA) as a:
        b = dict(a)
    real = edges(b, False)
    wrong = edges(b, True)
    out = {}
    for split in SPLITS:
        for mode in MODES:
            edge = dict(solo=np.zeros_like(real), field=real, sham=wrong)[mode]
            out[split + "_" + mode] = np.mean([fit(b, split, seed, edge) for seed in SEEDS], axis=0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
