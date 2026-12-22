"""Tanzanite. From silence after a flash to control of the first exchange.

At +32, project all 25 opposing pairs from both perspectives. Encode
each edge once per direction with shared weights, then pool by player
and by coalition. Each side competes over its five slots plus no unique
shooter. Conditional on first shooter, branch on damage, winning damage
timing, subsequent death, and an ally trading a dead first shooter.
Also model late first fire. The second set of heads predicts the same
nested tasks by independent six-way choices from the same hidden state.

Primary is the strict receiving-side six-class Brier on clean first
shooters compared with the direct clean head. Train both sides and
also fit receiving-only, direct-only, tree-only and projection,
report and sound controls. Development only. Predictions are averaged
after integrating branches within each seed, never on realized labels.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from tanzanitebank16 import BANK, OUT, SPLIT
from torch.nn import functional as F

SEEDS = (161, 162, 163)
TASK = ("fire", "hit", "ahead", "clean", "late", "death", "trade")
TEST = ("static", "back", "markers", "quiet", "sound", "receiver", "direct", "alone", "local", "long")
BATCH = 28
STEPS = 138


def path(s, k):
    return OUT / f"tanzanitenet-{s}-{k}-local.npz"


def tensor(v):
    return torch.as_tensor(v, device="cuda")


def inputs(z, key):
    pos = z["pos"]
    current = pos[..., 3, :]
    old = pos[..., 1, :]
    sides = z["order"] < 5
    receive = np.broadcast_to(np.arange(2)[None, :, None] == 0, sides.shape)
    throw = z["order"] == z["who"][:, None, None]
    fire = (current[..., 8] > 0) & (current[..., 9] == 0)
    step = z["step"].clip(0, 5)
    if key == "quiet":
        step = step * 0
    if key == "sound":
        step = np.roll(step, 1, 2)
    flash = pos[..., 1:, 14]
    new = z["fresh"]
    if key == "markers":
        flash = np.roll(flash, 1, 2)
        new = np.roll(new, 1, 2)
    mobile = np.linalg.norm(current[..., :2] - pos[..., 2, :2], axis=-1) / 60
    angle = np.deg2rad(current[..., 3] - old[..., 3])
    clear = fire * (flash[..., 2] == 0)
    actor = np.stack(
        np.broadcast_arrays(
            sides,
            receive,
            throw,
            z["seconds"][:, None, None] / 90,
            current[..., 5] / 100,
            current[..., 6] / 100,
            current[..., 7] / 5000,
            fire,
            current[..., 9],
            current[..., 10],
            current[..., 11],
            mobile,
            np.sin(angle),
            np.cos(angle),
            new,
            clear,
            *np.moveaxis(flash, 3, 0),
            *np.moveaxis(step, 3, 0),
        ),
        axis=-1,
    )

    def both(a, b):
        return np.stack([a, b.transpose(0, 2, 1)], 1)

    def geo(tag):
        line, rev, dist, aim, foe, inc, rush, mine, theirs = np.moveaxis(z[tag], 3, 0)
        light = both(line, rev)
        prox = both(np.exp(-dist / 750), np.exp(-dist / 750))
        sharp = both(np.exp(-aim / 18), np.exp(-foe / 18))
        visible = both(mine, theirs)
        return light, prox, sharp, visible

    line, near, dot, now = geo("current")
    _, _, _, prior = geo("frozen")
    future = geo({"static": "current", "back": "reverse"}.get(key, "advance"))
    lit, distance, aim, later = future

    def opp(a):
        return a[:, ::-1].swapaxes(2, 3)

    def enemy(a):
        return a[:, ::-1, None, :]

    movement = z["current"]
    pace = both(movement[..., 5], movement[..., 6]) / 60
    noise = enemy(step.sum(-1) > 0) * near
    edge = np.stack(
        np.broadcast_arrays(
            line,
            near,
            dot,
            now,
            opp(now),
            prior,
            now - prior,
            dot * near,
            pace,
            opp(pace),
            lit,
            distance,
            aim,
            later,
            opp(later),
            later - now,
            aim * distance,
            clear[..., None] * later,
            enemy(clear) * opp(later),
            enemy(flash[..., 2]) * later,
            noise,
            noise * dot,
            noise * later,
            enemy(fire),
            enemy(throw),
        ),
        axis=-1,
    )
    summaries = np.concatenate([actor, edge.max(3)], axis=-1)
    if key == "local":
        edge *= 0
    assert np.isfinite(summaries).all() and np.isfinite(edge).all()
    return tensor(summaries.astype("f")), tensor(edge.astype("f"))


def scale(x, u):
    n = x.shape[0]
    a = x.reshape(n, -1, x.shape[-1])
    w = tensor(u.astype("f"))
    w = w / w.sum(1, keepdim=True)
    m = w @ a.mean(1)
    sd = (w @ (a**2).mean(1) - m**2).clamp_min(0.05**2).sqrt()
    shape = (len(u),) + (1,) * (x.ndim - 1) + (a.shape[-1],)
    return m.reshape(shape), sd.reciprocal().reshape(shape)


class Model(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(d, h, scale=1.0):
            return torch.nn.Parameter(torch.randn(n, d, h, device="cuda") * (scale / d**0.5))

        self.edge = weight(de, 16)
        self.actor = weight(da, 32)
        self.mix = weight(16, 32)
        self.pool = weight(64, 32, 0.6)
        self.head = weight(32, 15, 0.35)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 1, 1, 15, device="cuda"))
        self.offset = tensor(
            np.array([-3.0, -0.4, 1.0, -1.0, -0.7, -0.5, -1.0, -1.7, -3.0, -4.0, -4.0, -4.6, -4.5, -4.4, -6.0], "f")
        )

    def forward(self, x, e):
        n, b = x.shape[:2]
        h = F.silu(e.reshape(n, b * 50, -1) @ self.edge).reshape(n, b * 10, 5, 16).amax(2)
        x = F.silu(x.reshape(n, b * 10, -1) @ self.actor + h @ self.mix)
        x = F.dropout(x, 0.22, self.training)
        side = x.reshape(n, b, 2, 5, 32).mean(3)
        shared = torch.cat([side, side.flip(2)], -1).flatten(1, 2) @ self.pool
        unit = x.reshape(n, b, 2, 5, 32) + shared.reshape(n, b, 2, 1, 32)
        h = F.dropout(unit.flatten(1, 3), 0.15, self.training)
        return (h @ self.head).reshape(n, b, 2, 5, 15) + self.bias + self.offset


def loss(out, target, key):
    first, hit, ahead, _, _, down, _ = target.unbind(-1)
    # Choice includes an explicit no-shooter alternative with logit zero.
    raw = torch.cat([out[..., :1], out[..., 8:]], -1)
    answer = torch.cat([first[..., None], target], -1)
    choice = F.pad(raw, (0, 0, 0, 1)).logsumexp(3) - (raw * answer).sum(3)
    mask = torch.stack([first, hit, first - hit, hit - ahead, ahead, first, down], -1)
    labels = torch.stack([hit, ahead, down, down, down, target[..., 4], target[..., 6]], -1)
    cond = F.binary_cross_entropy_with_logits(out[..., 1:8], labels, reduction="none")
    joint = choice[..., 0] + (cond * mask).sum((3, 4))
    direct = choice[..., 1:].mean(-1)
    value = joint + direct
    if key == "direct":
        value = direct
    if key == "alone":
        value = joint
    if key == "receiver":
        value = value[:, :, :1]
    return value.mean((1, 2)).sum()


def predict(out):
    raw = torch.cat([out[..., :1], out[..., 8:]], -1)
    choice = F.pad(raw, (0, 0, 0, 1)).softmax(3)[..., :5, :]
    first = choice[..., 0]
    contact, lead, miss, second, won, late, ret = out[..., 1:8].sigmoid().unbind(-1)
    hit = first * contact
    ahead = hit * lead
    survive = ahead * (1 - won)
    down = (first - hit) * miss + (hit - ahead) * second + ahead * won
    branch = torch.stack([first, hit, ahead, survive, first * late, down, down * ret], -1)
    return torch.stack([branch, choice[..., 1:]], -1)


def fit(args, split, key, seed, model_type=Model, criterion=loss, forecast=predict):
    x, e, y = args
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    m, s = scale(x, tr)
    a, c = scale(e, tr)
    model = model_type(n, x.shape[-1], e.shape[-1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.006, weight_decay=0.25, fused=True)
    steps = STEPS * (2 if key == "long" else 1)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(h), (steps, BATCH)) for h in tr]))

    def run(k):
        return model(((x[k] - m) * s).clamp(-4, 4), ((e[k] - a) * c).clamp(-4, 4))

    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        criterion(run(k), y[k], key).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        good = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        pred = torch.cat([forecast(run(k)) for k in ix.split(40, 1)], 1)
        return pred[good][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        z = dict(f)
    y = tensor(z["label"].astype("f"))
    for s in SPLIT:
        for k in ("both",) + (TEST if s == "strict" else ()):
            start = time.monotonic()
            x, e = inputs(z, k)
            pred = torch.stack([fit((x, e, y), z[s], k, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert pred.shape == (*z["label"].shape, 2)
            assert np.isfinite(pred).all() and pred.min() >= 0 and pred.sum(2).max() < 1.00001
            q = pred[..., 0]
            assert (np.diff(q[..., :4], axis=3) <= 1e-6).all()
            assert (q[..., 3] + q[..., 5] <= q[..., 0] + 1.0e-6).all()
            assert (q[..., 6] <= q[..., 5] + 1.0e-6).all()
            np.savez(path(s, k), r=z["r"], tick=z["tick"], pred=pred)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
