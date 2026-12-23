"""Use separate heads for initiating a turn and choosing its sign.
Compare with two independent probabilities on identical inputs.
Add small movement, proximity to the incident, and concentration of
nearby shots and steps. All histories end one tick before impact.
"""

import time

import numpy as np
from crocoiteonsetnet16 import (
    ROOT,
    F,
    Graph,
    at,
    development,
    events,
    features,
    g,
    rotate,
    sample,
    targets,
    tensor,
    torch,
    wrap,
)

FILE = ROOT / "crocoiteonsethead-choice-local.npz"
STEPS = 260
BATCH = 48


def detail(z):
    make = features(z)
    count = events(z)
    live = z["live"]
    r = np.arange(len(live))[:, None]
    peer = rotate(live)
    far, a, b, c = [at(z, h) for h in (-32, -16, -8, -1)]
    yaw = np.deg2rad(c[:, :, 3])

    def motion(u, v):
        delta = wrap(v[:, :, 3] - u[:, :, 3])
        speed = np.linalg.norm(v[:, :, :2] - u[:, :, :2], axis=2)
        return np.stack([np.tanh(delta / 4), np.tanh(abs(delta) / 4), np.tanh(speed / 10)], 2)

    move = np.concatenate([motion(a, b), motion(b, c)], 2)
    old = np.concatenate([motion(far, a), motion(a, b)], 2)
    delta = c[:, None, :, :3] - c[:, :, None, :3]
    bearing = np.arctan2(delta[:, :, :, 1], delta[:, :, :, 0]) - yaw[:, :, None]
    dist = np.linalg.norm(delta, axis=3)
    ids = np.arange(10)

    def locate(j):
        q = j[:, None]
        theta = bearing[r, ids, q]
        return np.stack([np.sin(theta), np.cos(theta), np.exp(-dist[r, ids, q] / 800)], 2)

    role = np.concatenate([locate(z["i"]), locate(z["j"])], 2)

    def cues(delay):
        out = []
        opp = ids[:, None] // 5 != ids // 5
        for key in ("shot", "step"):
            recent = (count(key, -33 - delay, -1 - delay) > 0) & live
            w = recent[:, None, :] * opp * np.exp(-dist / 900)
            out.extend([w.max(2), (w * np.sin(bearing)).sum(2), (w * np.cos(bearing)).sum(2)])
        return np.stack(out, 2)

    sound = cues(0)
    past = cues(32)

    def design(mode):
        base = "mute" if mode == "mute" else "full"
        x, e = make(base)
        v = move
        a = role
        h = sound
        if mode == "coarse":
            v = move * 0
        if mode == "prior":
            v = old
        if mode == "noactor":
            a = role * 0
        if mode == "wrong":
            a = role[r, peer]
        if mode == "lag":
            h = past
        if mode == "mute" or mode == "nocue":
            h = sound * 0
        if mode == "basic":
            v, a, h = move * 0, role * 0, sound * 0
        extra = np.concatenate([v, a, h], 2) * live[:, :, None]
        return torch.cat([x, tensor(extra.astype("f"))], 2), e

    return design


def fit(x, e, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    net = Graph(len(tr), x.shape[-1], e.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.005, weight_decay=0.5, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v = x[ix]
        p = net(v, e[ix])
        obs = y[ix]
        if mode == "independent":
            loss = F.binary_cross_entropy_with_logits(p, obs, reduction="none")
        else:
            turn = obs[..., :2].sum(3)
            label = torch.cat([turn.unsqueeze(3), obs[..., 0:1], obs[..., 2:]], 3)
            loss = F.binary_cross_entropy_with_logits(p, label, reduction="none")
            weight = torch.ones_like(loss)
            weight[..., 1] = turn
            loss = loss * weight
        (loss * v[..., 0:1]).sum().div(640).backward()
        opt.step()
        if step >= 140:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS - 140))
        result = np.zeros((len(y), 10, 6), "f")
        for block in range(0, te.sum(1).max(), 256):
            indexes = [np.flatnonzero(h)[block : block + 256] for h in te]
            ids = tensor(np.stack([np.resize(j, 256) for j in indexes]))
            out = (net(x[ids], e[ids]).sigmoid() * x[ids][..., 0:1]).cpu().numpy()
            if mode != "independent":
                onset = out[..., 0].copy()
                out[..., 0] = onset * out[..., 1]
                out[..., 1] = onset - out[..., 0]
            for j, v in enumerate(indexes):
                result[v] = out[j, : len(v)]
        return result


def main():
    torch.use_deterministic_algorithms(True)
    start = time.monotonic()
    d = development()[0]
    z = sample()
    make = detail(z)
    y = tensor(targets(z)[0].astype("f"))
    save = {k: z[k] for k in ("r", "t", "i", "j")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("basic", "full", "independent", "coarse", "prior", "noactor", "wrong", "nocue", "mute", "lag"):
            if split != "strict" and mode not in ("basic", "full", "independent", "coarse", "mute"):
                continue
            x, e = make(mode)
            p = np.mean([fit(x, e, y, tr, te, seed, mode) for seed in (411, 412, 413)], 0)
            assert np.isfinite(p).all()
            save[split + "_" + mode] = p
            print(split, mode, round(time.monotonic() - start, 2), flush=True)
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
