"""Shared candidate scores. Learn identity on unique exchanges inside
each training partition, then evaluate every live player without filtering."""

import numpy as np
from crocoitefrontten16 import RAY, ROOT, at, degrees, development, events, g, sample, torch
from crocoiterescuenet16 import F, tensor
from crocoiteroutedata16 import FILE as DATA

FILE = ROOT / "crocoiteroutenet-choice-local.npz"


def prepare(z):
    with np.load(DATA) as f:
        a = dict(f)
    s, q, w, o, valid, key = [a[k] for k in ("s", "q", "w", "opponent", "valid", "key")]
    with np.load(RAY) as f:
        np.testing.assert_array_equal(s, f["s"])
        moves, peer, has = [f[k] for k in ("moves", "peer", "has")]
    r = q[:, None]
    u = w[:, None]
    x = at(z, 32)[s]
    prev = at(z, 24)[s]
    mid = at(z, 16)[s]
    pose = mid.copy()
    pose[:, :, 3:5] = x[:, :, 3:5]
    theta = degrees(x)
    angle = theta[r, u, o]
    away = theta[r, o, u]
    view = z["view"][s, 7]
    aim = view * np.exp(-theta / 10) * (x[:, :, 14, None] <= 0)
    dist = np.linalg.norm(x[r, o, :3] - x[r, u, :3], axis=2)
    past = np.linalg.norm(prev[r, o, :3] - prev[r, u, :3], axis=2)
    role = o == key[:, None]
    basic = np.stack(
        [
            dist,
            np.exp(-dist / 500),
            angle,
            np.exp(-angle / 12),
            away,
            np.exp(-away / 12),
            view[r, u, o],
            view[r, o, u],
            z["veil"][s, 7][r, u, o],
            z["view"][s, 5][r, u, o],
            past - dist,
            x[r, o, 5],
            x[r, o, 7],
            x[r, o, 14] > 0,
            role,
        ],
        2,
    )

    def rays(m):
        return np.concatenate([moves[r, u, o, m], moves[r, o, u, m]], 2)

    paths = [rays(m) for m in range(4)]
    cover = (np.arange(10)[None, None, :] // 5 == u[:, :, None] // 5) & (np.arange(10)[None, None, :] != u[:, :, None])

    def support(l):
        incoming = aim.transpose(0, 2, 1)[r, l] * cover
        outgoing = aim[r, l] * cover
        return np.stack([incoming.max(2), incoming.sum(2), outgoing.max(2), outgoing.sum(2)], 2)

    pair = support(o)
    donor = np.where(has[r, o], peer[r, o], o)
    wrong = support(donor)
    count = events(z)
    clock = (100 * z["r"][s, None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s, None]
    change = (degrees(mid) - degrees(pose))[r, u, o]
    gap = np.linalg.norm(mid[r, o, :3] - mid[r, u, :3], axis=2)

    def cues(l):
        seq = []
        for name in ("shot", "step", "give", "take"):
            c = count(name, 0, 16, clock)[r, l]
            seq.extend([c, count(name, 16, 32, clock)[r, l], np.exp(-gap / 850) * c * change])
        return np.stack(seq, 2)

    sound = cues(o)
    fake = cues(donor)

    def make(mode):
        m = {"reverse": 1, "source": 2, "target": 3}.get(mode, 0)
        pack = np.concatenate(
            [
                basic,
                paths[m] * (mode != "none"),
                (wrong if mode == "wrong" else pair) * (mode != "solo"),
                (fake if mode == "emitter" else sound) * (mode != "mute"),
            ],
            2,
        )
        return np.where(valid[:, :, None], pack, 0).astype("f")

    a.update(distance=dist, angle=angle)
    return a, make


def fit(x, valid, y, tr, te, seed):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[2]

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / a**0.5)

    params = [layer(d, 16), layer(16, 1), layer(d, 1)]
    opt = torch.optim.AdamW(params, lr=0.014, weight_decay=0.6, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    vec = [x[t][valid[t]] for t in tr]
    mu = tensor(np.stack([v.mean(0) for v in vec])[:, None, None])
    sd = tensor(np.stack([v.std(0) for v in vec])[:, None, None]).clamp_min(0.03)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(t), (180, 96)) for t in tr]))
    x = tensor(x)
    mask = tensor(valid)
    y = tensor(y.astype(np.int64))

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5).flatten(1, 2)
        h = F.dropout(F.silu(z @ a), 0.3, training)
        return (h @ b + z @ c).reshape(n, -1, 5).masked_fill(~mask[ix], -1e4)

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(run(ix, params, True).flatten(0, 1), y[ix].flatten(), reduction="sum")
        (loss / 96).backward()
        opt.step()
        if step >= 90:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 90)
    with torch.no_grad():
        out = np.zeros((len(valid), 5), "f")
        for start in range(0, te.sum(1).max(), 512):
            ix = tensor(np.stack([np.resize(np.flatnonzero(t), start + 512)[start:] for t in te]))
            pred = run(ix, avg, False).softmax(2).cpu().numpy()
            for k, t in enumerate(te):
                ids = np.flatnonzero(t)[start : start + 512]
                out[ids] = pred[k, : len(ids)]
        np.testing.assert_allclose(out.sum(1), 1, atol=1e-5)
        return out


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    a, make = prepare(z)
    s = a["s"][a["q"]]
    y = a["target"]
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        train = tr[:, s] & (y < 5) & (a["valid"].sum(1) > 1)
        for mode in ("full", "none", "reverse", "source", "target", "wrong", "solo", "emitter", "mute"):
            if split != "strict" and mode in ("source", "target", "wrong", "emitter"):
                continue
            mat = make(mode)
            pred = np.mean([fit(mat, a["valid"], y, train, te[:, s], seed) for seed in (181, 182)], 0)
            a[split + "_" + mode] = pred
            print(split, mode, pred.max(1).mean(), flush=True)
    np.savez(FILE, **a)


if __name__ == "__main__":
    main()
