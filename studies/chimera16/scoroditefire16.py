"""Scorodite. Joint hazards after a nonlethal wound in development.

A shared GPU encoder uses both sides' remaining players to forecast
which of the original pair dies first, who kills them, when, whether
the other dies too and whether a trade follows. Products are integrated
within seed. The residual killer slot covers other causes. Survival
endpoint stays two seconds from impact across repeated readings.
Use wound and followup reads together in training, hold out whole
series, teams and event, additionally map in strict. Each risk interval
starts after the read. No player ID or held outcome enters training.

Primary at +8 ticks, four-way survival Brier vs a standalone direct
model with the same encoder. Also test against the jointly trained
direct head, teammate action permutations, sound, projection, motion,
frozen positions and no ally detail. The event control refreshes roster,
resources, firing and flash, retaining the wound pose, aim, geometry,
reports, movement and interactions. Stale keeps roster and clock.
"""

import time
from hashlib import sha256

import numpy as np
from history16 import OUT, development
from rhodonitecue16 import groups
from scoroditebank16 import ENDS, read
from tanzanitenet16 import SEEDS, F, fit, tensor, torch

FILE = OUT / "scoroditefire-replay-local.npz"
MAIN = ("race", "direct", "event", "solo")
TEST = ("wrong", "stale", "silent", "nostep", "back", "static", "flat")


def design(z, k):
    n = len(z["r"])
    slot = np.arange(5)
    use = z["use"]
    info = z["info"].copy()
    wall = z["wall"].copy()
    act, loc, dyn, rel, sound = [z[a].copy() for a in ("activity", "loc", "dynamic", "relation", "sound")]
    if k in ("stale", "event"):
        ix = z["idx"]
        if k == "stale":
            info[..., :-3] = info[ix, ..., :-3]
            act = act[ix]
        else:
            act[..., 10:] = act[ix, ..., 10:]
        wall, loc, dyn, rel, sound = [a[ix] for a in (wall, loc, dyn, rel, sound)]
    if k == "wrong":
        # Permute non-focal live actions while keeping the slot's lines
        # and distance. Recompute lock from the reassigned aim.
        peer = np.broadcast_to(slot, use.shape).copy()
        for shift in [3, 2, 1]:
            ix = (slot - 1 + shift) % 4 + 1
            peer = np.where(use[:, :, ix] & (slot > 0), ix, peer)
        row = np.arange(n)[:, None, None]
        s = np.arange(2)[:, None]
        act, dyn, sound = [a[row, s, peer] for a in (act, dyn, sound)]
        seen = loc[..., 4]
        lock = seen * np.maximum(act[..., 12], act[..., 13])
        rel = np.stack(
            [lock, lock * act[..., 4], lock * act[..., 4] * (1 - act[..., 7]), lock * act[..., 8], act[..., 8] * seen],
            -1,
        )
        dyn[..., 6] = seen * dyn[..., 5]
        dyn[..., 8] = lock * dyn[..., 7]
        dyn[..., 9] = lock * dyn[..., 7] * act[..., 4]
    if k == "back":
        wall[..., 3:] = wall[..., [4, 3, 6, 5]]
    if k == "static":
        wall[..., 3:] = 0
        dyn *= 0
    if k == "silent":
        sound *= 0
    if k == "nostep":
        sound[..., :15] = 0
    detail = np.concatenate([loc, act, dyn, rel, sound], -1)
    detail *= use[..., None]
    if k == "solo":
        detail[:, :, 1:] = 0
    a = np.concatenate([info[..., :-3], wall[..., [0, 1, 2, 3, 5]], info[..., -3:]], -1)
    b = np.pad(detail, ((0, 0), (0, 0), (0, 1), (0, 0)))
    flags = np.broadcast_to(np.stack([np.arange(6) == 0, np.arange(6) == 5], -1), (*b.shape[:-1], 2))
    live = np.pad(use, ((0, 0), (0, 0), (0, 1)), constant_values=True)
    assert live.mean() < 1
    return tensor(a), tensor(np.concatenate([b, flags, live[..., None]], -1).astype("f"))


def target(z):
    first = z["pair"].min(1)
    died = z["pair"] <= 128
    state = np.eye(4)[died[:, 0] + 2 * died[:, 1]]
    event = z["code"].reshape(len(first), 12)
    clock = np.searchsorted(ENDS, first)[:, None] == np.arange(5)
    assert np.array_equal(event.sum(1), clock.sum(1))
    assert not (z["trade"] & ~event.any(1)).any()
    return np.c_[event, clock, state, z["trade"], z["win"]].astype("f")


class Duel(torch.nn.Module):
    def __init__(self, n, dx, de):
        super().__init__()

        def param(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.board = param(dx, 32)
        self.player = param(de - 1, 32)
        self.fuse = param(32 * 4, 32)
        self.threat = param(32, 11, 0.5)
        self.out = param(64, 5, 0.45)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 11, device="cuda"))
        self.offset = tensor(np.array([-4.0, -4.0, -3.6, -3.8, -3.7, -1.5, -1.5, -1.5, -1.5, -1.5, -1.9], "f"))

    def forward(self, x, e):
        n, b = x.shape[:2]
        live = e[..., -1:] > 0
        h = (e[..., :-1].reshape(n, b * 12, -1) @ self.player).reshape(n, b, 2, 6, 32)
        g = (x.reshape(n, b * 2, -1) @ self.board).reshape(n, b, 2, 32)
        h = F.silu(h) * live
        team = torch.cat([h[:, :, :, 0], h[:, :, :, 1:5].amax(3)], -1)
        pooled = torch.cat([team, team.flip(2)], -1)
        fused = g + (pooled.reshape(n, b * 2, 128) @ self.fuse).reshape(n, b, 2, 32)
        raw = F.dropout(F.silu(fused).reshape(n, b, 64), 0.18, self.training) @ self.out
        emb = F.silu(fused.unsqueeze(3) + h).reshape(n, b * 12, 32)
        q = F.dropout(emb, 0.18, self.training) @ self.threat + self.bias + self.offset
        q = q.reshape(n, b, 12, 11)
        phase = x[:, :, 0, -3:] > 0
        closed = torch.stack([~phase[..., 0], phase[..., 2]], -1)
        t = q[..., :5].masked_fill(~live.reshape(n, b, 12, 1) | F.pad(closed, (0, 3)).unsqueeze(2), -1.0e4)
        return t, q[..., 5:10], q[..., 10], raw


def objective(out, y, _):
    t, b, c, d = out
    event, clock, state, trade, win = y.split([12, 5, 4, 1, 1], -1)
    link = event.unsqueeze(-1) * clock.unsqueeze(-2)
    if Duel.kind == "flat":
        mass = F.pad(t.flatten(-2), (0, 1)).logsumexp(-1)
    else:
        mass = (F.pad(t, (0, 0, 0, 1)).logsumexp(2) * (1 - clock.cumsum(-1) + clock)).sum(-1)
    first = mass - (t * link).sum((2, 3))
    next_ = ((F.softplus(b) - state[..., 3:, None] * b) * link).sum((2, 3))
    back = ((F.softplus(c) - trade * c) * event).sum(2)
    joint = -(d[..., :4].log_softmax(-1) * state).sum(2)
    price = (F.softplus(d[..., 4:]) - win * d[..., 4:]).squeeze(-1)
    loss = joint + 0.35 * price
    if Duel.kind != "direct":
        loss = loss + first + next_ + 0.3 * back
    return loss.mean(1).sum()


def decode(out):
    t, b, c, d = out
    if Duel.kind == "flat":
        mass = F.pad(t.flatten(-2), (0, 1)).softmax(-1)[..., :-1].reshape_as(t)
    else:
        hazard = F.pad(t, (0, 0, 0, 1)).softmax(2)
        mass = hazard[:, :, :12] * F.pad(hazard[:, :, 12:, :4].cumprod(-1), (1, 0), value=1.0)
    second = mass * b.sigmoid()
    one = (mass - second).sum(3).reshape(*t.shape[:2], 2, 6).sum(-1)
    fate = torch.cat([(1 - mass.sum((2, 3))).clamp_min(0).unsqueeze(-1), one, second.sum((2, 3)).unsqueeze(-1)], -1)
    return torch.cat(
        [
            fate,
            d[..., :4].softmax(-1),
            d[..., 4:].sigmoid(),
            mass.sum(-1),
            (mass.sum(-1) * c.sigmoid()),
            (mass - second).sum(-1),
            mass.sum(2),
        ],
        -1,
    )


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    d = development()[0]
    z = read()
    label = target(z)
    y = tensor(label)
    splits = dict(groups(d, dict(r=z["r"], frame=d.iloc[z["r"]])))
    digest = sha256()
    save = {a: z[a] for a in ["r", "tick", "age"]}
    for k in MAIN + TEST:
        Duel.kind = k
        args = (*design(z, k), y)
        for s, cv in splits.items():
            if k in TEST and s != "strict":
                continue
            assert not (cv[0] & cv[1]).any() and (cv[1].sum(0) == 1).all()
            start = time.monotonic()
            q = (
                torch.stack([fit(args, cv, "short", seed, Duel, objective, decode) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() < 1.00001
            for j in [0, 4]:
                np.testing.assert_allclose(q[:, j : j + 4].sum(1), 1, atol=1e-6)
            assert (q[:, 21:33] <= q[:, 9:21] + 1.0e-6).all()
            assert not q[:, 9:21].reshape(-1, 2, 6)[:, :, :5][~z["use"]].any()
            assert not q[:, 45:][np.array(ENDS) <= z["age"][:, None]].any()
            digest.update(q.tobytes())
            j = 4 if k == "direct" else 0
            score = ((q[:, j : j + 4] - label[:, 17:21]) ** 2).sum(1)
            print(
                s,
                k,
                round(time.monotonic() - start, 2),
                torch.cuda.max_memory_allocated() // 2**20,
                [round(float(score[z["age"] == a].mean()), 6) for a in [0, 8, 16]],
                flush=True,
            )
            out = q if k == "race" and s == "strict" else q[:, :9]
            save[s + "_" + k] = np.rint(out * 65535).astype("u2")
    np.savez_compressed(FILE, digest=digest.hexdigest(), **save)
    print(digest.hexdigest())


if __name__ == "__main__":
    main()
