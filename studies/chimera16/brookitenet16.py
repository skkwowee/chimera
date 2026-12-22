"""Brookite. Marginalize 31 possible first opponent appearances.

Use +32 development clocks from Anatase. Each of two quiet players
may first see any one of five rivals in three windows ending at
24, 56 and 96 ticks after the read. A null class includes no sampled
appearance by 96 ticks. Project all players using data through the
read. Later geometry is only a training label and scoring reference.

For each hypothetical appearance score the 10 possible first shooter
and first damaged rival pairs or none. Learn effects for same actor,
same target, both, neither and no appearance. Average over the full
31-state forecast, not the true appearance. Training splits ties in
each label independently. Primary is strict 11-state Brier vs the direct
head from the same shared representation. Compare against the simpler
shot-to-hit tree as well. A stricter alternative only credits a first
appearance strictly before either teammate fires or takes gun damage.
"""

import time

import numpy as np
from anataseactive16 import Separate
from anatasenet16 import OUT, SEEDS, SPLIT, F, design, fit, load, objective, prediction, tensor, torch
from brookitebank16 import FUTURE, labels

TEST = ("still", "reverse", "swap", "veil", "nodir", "wrong", "silent", "nohelp", "restricted", "flat", "long")
MAIN = ("screen", "before")


def path(s, k):
    return OUT / f"brookitenet-{s}-{k}-local.npz"


def target(z):
    with np.load(FUTURE) as f:
        for k in ("r", "tick"):
            np.testing.assert_array_equal(f[k], z[k])
        lag, y = labels(f["screen"])
    deadline = np.minimum(z["fire"], z["incoming"]).min(1)
    return dict(screen=y, before=y * (lag < deadline)[:, None, None, None])


def relation():
    outcome = np.arange(10)[:, None]
    edge = np.arange(30)[None, :] // 3
    same = (outcome // 5 == edge // 5).astype(int) + 2 * (outcome % 5 == edge % 5)
    code = same * 3 + np.arange(30) % 3
    return np.c_[code, np.full(10, 12)].astype("i8")


class Window(Separate):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.index = tensor(relation())
        self.by_edge = torch.nn.Parameter(torch.zeros(n, 24, 18, device="cuda"))
        self.by_actor = torch.nn.Parameter(torch.zeros(n, 32, 18, device="cuda"))
        self.shift2 = torch.nn.Parameter(torch.zeros(n, 1, 1, 18, device="cuda"))
        self.constant = tensor(np.array([-5.0] * 3 + [-4.3] * 15, "f"))
        # Logit offsets initialize the match cases. No impossible
        # transition is imposed when first contact is off screen.
        self.offset2 = tensor(np.array([-1.5] * 3 + [0.0] * 3 + [0.4] * 3 + [4.0] * 3 + [-1.0], "f"))

    def emit(self, out, h, msg, live):
        return out

    def forward(self, x, e):
        n, b = x.shape[:2]
        live = e[..., -1] > 0
        msg = F.silu(e[..., :-1].reshape(n, b * 10, -1) @ self.edge)
        msg = F.dropout(msg, 0.12, self.training)
        value = msg.reshape(n, b * 2, 5, -1).masked_fill(~live.reshape(n, b * 2, 5, 1), -1e4).amax(2)
        h = F.silu(x.flatten(1, 2) @ self.actor + value @ self.pair)
        peer = (h @ self.peer).reshape(n, b, 2, 32).flip(2).flatten(1, 2)
        representation = F.dropout(h + peer, 0.25, self.training)
        unit = (representation @ self.head).reshape(n, b, 2, 15) + self.bias + self.offset
        match = (msg @ self.identify).reshape(n, b, 2, 5, 2).masked_fill(~live[..., None], -1e4)
        direct = (match[..., 1] + self.origin(representation, unit) - 1.4).flatten(-2)
        base = (unit[:, :, None], match[..., 0], F.pad(direct, (0, 1)))
        extra = (msg @ self.by_edge).reshape(n, b, 2, 5, 18) + (representation @ self.by_actor).reshape(n, b, 2, 1, 18)
        logits = extra.reshape(n, b, 10, 18) + self.shift2
        live = live.flatten(2)
        onset = (logits[..., :3] + self.constant[:3]).masked_fill(~live[..., None], -1e4)
        screen = F.pad(onset.flatten(-2), (0, 1))
        # Select the relation of every proposed hit to every possible
        # first view. Null appearance uses the last offset.
        effect = logits[..., 3:16] + self.offset2
        if getattr(self, "flat", False):
            effect = 0 * effect
        bias = effect.gather(-1, self.index.expand(n, b, 10, 31))
        raw = logits[..., 16] + self.constant[16]
        cond = (raw[..., None] + bias).masked_fill(~live[..., None], -1.0e4)
        # Unconditional check, no reuse of a direct damage logit.
        compare = F.pad((logits[..., 17] + self.constant[17]).masked_fill(~live, -1.0e4), (0, 1))
        return self.emit((base, screen, F.pad(cond.transpose(-1, -2), (0, 1)), compare), representation, msg, live)


class Flat(Window):
    flat = True


def loss(out, y, k):
    base, p, q, raw = out
    main = objective(base, y[..., :12], k)
    event = y[..., 12:].flatten(2)
    weight = torch.cat([event, (1 - event.sum(2, keepdim=True)).clamp_min(0)], -1)
    outcome = y[..., 7:12].flatten(2)
    logp = -(weight * p.log_softmax(-1)).sum(2)
    future = q.logsumexp(-1) - (q[..., :10] * outcome[:, :, None, :]).sum(-1)
    direct = raw.logsumexp(-1) - (raw[..., :10] * outcome).sum(-1)
    return main + (0.7 * logp + 0.5 * (future * weight).sum(2) + 0.5 * direct).mean(1).sum()


def forecast(out):
    base, p, q, raw = out
    a = prediction(base)
    n, b = a.shape[:2]
    onset = p.softmax(-1)
    joint = onset[..., None] * q.softmax(-1)[..., :10]
    pair = joint.sum(2)
    same = joint[:, :, :30].reshape(n, b, 10, 3, 10).diagonal(dim1=2, dim2=4).sum(2)

    def sides(v):
        return v.reshape(n, b, 2, -1)

    return torch.cat([a, sides(onset[..., :30]), sides(pair), sides(same), sides(raw.softmax(-1)[..., :10])], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    goals = target(z)
    for s in SPLIT:
        for k in MAIN + (TEST if s == "strict" else ()):
            start = time.monotonic()
            y = goals.get(k, goals["screen"]).reshape(len(z["r"]), 2, 15)
            y = tensor(np.concatenate([z["label"], z["weights"], y], -1).astype("f"))
            x, e = design(z, k)
            args = (x, e, y)
            net = Flat if k == "flat" else Window
            pred = [fit(args, z[s], k, seed, net, loss, forecast) for seed in SEEDS]
            q = torch.stack(pred).mean(0).cpu().numpy()
            assert q.shape == (*y.shape[:2], 59) and np.isfinite(q).all() and q.min() >= 0
            for left, right in [(29, 44), (44, 49), (49, 54), (54, 59)]:
                assert q[:, :, left:right].sum((1, 2)).max() <= 1.00001
            assert (q[:, :, 49:54] <= q[:, :, 44:49] + 1e-6).all()
            assert (q[:, :, 49:54] <= q[:, :, 29:44].reshape(len(q), 2, 5, 3).sum(3) + 1e-6).all()
            np.savez(path(s, k), r=z["r"], tick=z["tick"], pred=q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
