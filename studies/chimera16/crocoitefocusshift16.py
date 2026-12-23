"""Opening movement of the eight players outside a surviving duel.
Victim's nearer static site defines focus. A shift needs two samples."""

import numpy as np
from crocoitemapscore16 import setup
from crocoitemapsitenet16 import (
    ROOT,
    approach,
    at,
    cohort,
    degrees,
    development,
    events,
    g,
    inventory,
    refresh,
    sample,
    tensor,
    torch,
)
from crocoitepulsevalue16 import updated
from seleniteview16 import roll

FILE = ROOT / "crocoitefocusshift-opening-local.npz"


def opening(z):
    b = setup(z)[0]
    order = np.lexsort((b["i"], b["j"], b["t"], b["r"]))
    first = order[np.unique(b["r"][order], return_index=True)[1]]
    full = np.flatnonzero(cohort(z))[first]
    use = (at(z, 16)[full, :, 5] > 0).all(1)
    return full[use], first[use]


def prepare(d, z):
    q, ix = opening(z)
    b = {k: z[k][q] for k in ("r", "t", "i", "j")}
    row = np.arange(len(q))
    offsets = (-16, 16, 128, 192, 256, 320)
    poses = np.stack([at(z, h)[q] for h in offsets])
    a = poses[1]
    x = np.concatenate(poses)
    r = np.tile(b["r"], len(offsets))
    dist = approach(d, dict(x=x[:, None].repeat(2, axis=1), r=r, live=np.ones(x.shape[:2], bool)))
    dist = -850 * np.log(dist[:, :, :, 0].clip(1e-12)).reshape(len(offsets), len(q), 10, 2)
    focus = dist[1, row, b["j"]].argmin(1)
    near = np.take_along_axis(dist, focus[None, :, None, None], 3)[..., 0]
    gap = 2 * near - dist.sum(3)
    other = (np.arange(10) != b["i"][:, None]) & (np.arange(10) != b["j"][:, None])
    ct = np.arange(10) >= 5
    allowed = other & (~ct | (gap[1] > 0))
    # Only outcomes below depend on future samples.
    h = np.array(offsets[2:])[:, None]
    valid = (b["t"] + h < z["plant"][q]) & (h <= z["remaining"][q])
    move = np.linalg.norm(poses[2:, :, :, :3] - a[None, :, :, :3], axis=3)
    delta = (gap[2:] - gap[1]) * np.where(ct, -1, 1)
    hit = (delta > 300) & (move > 150) & (poses[2:, :, :, 5] > 0) & valid[:, :, None] & allowed
    target = (hit[:-1] & hit[1:]).any(0)
    code = target[:, 5:].any(1).astype(int) + 2 * target[:, :5].any(1)
    mask = other
    peer = roll(other)
    count = events(z)
    clear = refresh(z)[q, 1, :, :, 0] & (ct[:, None] != ct)
    line = clear * (a[:, :, 14, None] <= 0) * np.exp(-degrees(a) / 10)
    space = np.linalg.norm(a[:, :, None, :3] - a[:, None, :, :3], axis=3)
    kit = inventory(z)[ix]
    base = updated(d, z)[q]
    toward = np.where(ct, -1, 1)
    velocity = (gap[1] - gap[0]) * toward
    start = gap[1] * toward
    speed = np.linalg.norm(a[:, :, :3] - poses[0, :, :, :3], axis=2)

    def make(mode):
        links = []
        for k in ("shot", "step", "take"):
            lag = -32 if mode == "old" else 0
            src = count(k, lag - 16, lag + 16)[q] > 0
            if mode == "source":
                src = src[row[:, None], roll(np.ones_like(other))]
            emissions = src[:, None, :] * np.exp(-space / (800 if k == "step" else 1600)) * (ct[:, None] != ct)
            links.extend([emissions.max(2), (emissions * ~clear).max(2)])
        signals = np.stack(links, 2)
        sight = np.stack([line.max(1), line.max(2), clear.any(2), a[:, :, 14] > 0], 2)
        if mode == "mute":
            signals *= 0
        if mode == "blind":
            sight *= 0
        if mode == "listener":
            signals = signals[row[:, None], peer]
            sight = sight[row[:, None], peer]
        motion = np.stack([velocity, speed, velocity.clip(0), np.maximum(velocity, 0) * (1 - 2 * (start > 0))], 2)
        if mode == "still":
            motion *= 0
        if mode == "wrong":
            motion = motion[row[:, None], peer]
        site = np.stack([start, np.abs(start), near[1], space[row, :, b["j"]], kit[:, :, 0] > 0], 2)
        unit = np.concatenate([site, motion, sight, signals], 2)
        parts = [base]
        for side in (ct, ~ct):
            on = mask & side
            parts.extend([np.where(on[:, :, None], unit, 0).sum(1) / 4, np.where(on[:, :, None], unit, -np.inf).max(1)])
        return unit, np.column_stack(parts)

    return b, allowed, target, code, make


F = torch.nn.functional


def fit(x, y, tr, te, seed, mode):
    torch.manual_seed(seed)
    n, d = len(tr), x.shape[1] + 1

    def layer(a, b):
        return torch.nn.Parameter(torch.randn(n, a, b, device="cuda") / (a**0.5))

    hidden, head, skip = layer(d, 32), layer(32, 5), layer(d, 5)
    params = [hidden, head, skip]
    opt = torch.optim.AdamW(params, lr=0.009, weight_decay=0.8, fused=True)
    avg = [torch.zeros_like(a) for a in params]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (180, 128)) for h in tr]))
    mu = tensor(np.stack([x[h].mean(0) for h in tr])[:, None])
    sd = tensor(np.stack([x[h].std(0) for h in tr])[:, None]).clamp_min(0.01)
    x = tensor(x)

    def run(ix, pars, training):
        a, b, c = pars
        z = ((x[ix] - mu) / sd).clamp(-5, 5)
        z = torch.cat([z, torch.ones_like(z[:, :, :1])], 2)
        return F.dropout(F.silu(z @ a), 0.3, training) @ b + z @ c

    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        p = run(ix, params, True)
        label = y[ix]
        if mode == "direct":
            loss = F.binary_cross_entropy_with_logits(p[:, :, 4], (label % 2).float(), reduction="sum")
        else:
            loss = F.cross_entropy(p[:, :, :4].flatten(0, 1), (label // 2).flatten(), reduction="sum")
        (loss / 128).backward()
        opt.step()
        if step >= 90:
            with torch.no_grad():
                for a, b in zip(avg, params, strict=True):
                    a.add_(b / 90)
    with torch.no_grad():
        width = te.sum(1).max()
        ids = tensor(np.stack([np.resize(np.flatnonzero(h), width) for h in te]))
        raw = run(ids, avg, False)
        p = torch.cat([raw[:, :, :4].softmax(2), raw[:, :, 4:].sigmoid()], 2).cpu().numpy()
        out = np.zeros((len(y), 5))
        for h, a in zip(te, p, strict=True):
            out[h] = a[: h.sum()]
        return out


def main():
    torch.use_deterministic_algorithms(True)
    d = development()[0]
    z = sample()
    b, _, _, code, make = prepare(d, z)
    y = tensor((2 * code + d.win.to_numpy()[b["r"]]).astype(np.int64))
    print(len(y), np.bincount(code), flush=True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), b["r"]):
        for mode in ("full", "still", "wrong", "mute", "blind", "old", "listener", "source", "direct"):
            if split != "strict" and mode in ("old", "source", "blind"):
                continue
            x = make(mode)[1].astype("f")
            p = np.mean([fit(x, y, tr, te, seed, mode) for seed in (301, 302, 303)], 0)
            b[split + "_" + mode] = p[:, 4:] if mode == "direct" else p[:, :4]
            print(split, mode, flush=True)
    np.savez(FILE, **b)


if __name__ == "__main__":
    main()
