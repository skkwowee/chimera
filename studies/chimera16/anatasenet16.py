"""Anatase. Can we predict which quiet teammate fires at whom?

At a half-second pause after a gun death, classify the next 1.5 s
among two candidate first shooters and five opponent targets, or no
unique shooter who lands damage. Compare integrated chain probabilities
with a simultaneous 11-way softmax on the same encoder. Also predict
timing, first exchange, survival and trades without knowing future
events at inference. All teams and player slots share weights.

Observer uses all live players' geometry, including unseen positions.
Restricted removes all enemy-specific inputs except live slots, and
retains aggregate teammate views and simulated cues. Neither mode
is a reconstruction of a player's actual information. Development only.
"""

import time

import numpy as np
from anatasebank16 import BANK, OUT, SPLIT
from anataserays16 import RAYS
from tanzanitenet16 import SEEDS, F, fit, loss, tensor, torch

TEST = (
    "silent",
    "wrong",
    "still",
    "reverse",
    "veil",
    "swap",
    "nohelp",
    "restricted_wrong",
    "restricted_silent",
    "long",
)
MAIN = ("observer", "nodir", "restricted", "counts")


def path(s, k):
    return OUT / f"anatasenet-{s}-{k}-local.npz"


def load():
    with np.load(BANK) as f:
        z = dict(f)
    with np.load(RAYS) as f:
        for k in ("tick", "r"):
            np.testing.assert_array_equal(f[k], z[k])
        z["rays"] = f["rays"]
    return z


def design(z, k):
    pos = z["pos"][:, 2]
    n = len(pos)
    row = np.arange(n)[:, None]
    me = z["i"] % 5
    live = pos[..., 5] > 0
    threat = live[:, 5:]
    assert threat.any(1).all()

    def relative(x):
        p = x[:, :, :3]
        delta = p[:, None, 5:] - p[:, :5, None]
        height = delta[..., 2]
        r = np.linalg.norm(delta, axis=-1)
        bearing = np.arctan2(delta[..., 1], delta[..., 0])
        yaw = np.deg2rad(x[..., 3])

        def focus(v):
            return np.exp(-np.rad2deg(np.arccos(np.cos(v).clip(-1, 1))) / 24)

        return np.exp(-r / 750), height, focus(bearing - yaw[:, :5, None]), focus(bearing + np.pi - yaw[:, None, 5:])

    near, height, angle, rival = relative(pos)
    old = relative(z["pos"][:, 1])
    active = (pos[..., 8] > 0) & (pos[..., 9] == 0) & live
    speed = np.linalg.norm(pos[:, :, :2] - z["pos"][:, 1, :, :2], axis=2) / 60
    enemy = pos[:, None, 5:]

    def top(v):
        # Strongest other current teammate pointed at each candidate.
        a = v * active[:, :5, None]
        keep = me[:, :, None] != np.arange(5)
        return (a[:, None] * keep[..., None]).max(2)

    hidden = np.stack([top(near * angle), top(near), top(rival * near)], -1)
    if k == "nohelp":
        hidden *= 0
    dist = near[row, me]
    aim = angle[row, me]
    facing = rival[row, me]
    raw = z["rays"][:, int(k == "reverse")].astype("f")
    if k == "still":
        raw = np.broadcast_to(raw[..., :1, :], raw.shape)
    if k == "swap":
        raw = raw[:, :, ::-1]
    light, smoke, alignment = np.moveaxis(raw, -1, 0)
    line = light if k == "veil" else light * (1 - smoke)
    view = line * alignment
    geom = np.stack(
        np.broadcast_arrays(
            dist,
            height[row, me] / 120,
            aim,
            facing,
            aim * dist,
            facing * dist,
            (near - old[0])[row, me],
            (angle - old[2])[row, me],
            (rival - old[3])[row, me],
            enemy[..., 5] / 100,
            enemy[..., 7] / 5000,
            active[:, None, 5:],
            enemy[..., 14] > 0,
            speed[:, None, 5:],
            z["initiator"][:, None, None] == z["order"][:, None, 5:],
        ),
        -1,
    )
    f = (
        np.concatenate(
            [geom, hidden, line[:, 0], line[:, 1], view[:, 0], view[:, 1], alignment[:, 0], alignment[:, 1]], -1
        )
        * threat[:, None, :, None]
    )
    if k.startswith("restricted") or k == "counts":
        f *= 0
    base = z["base"].copy()
    direction = z["peer"] if k in ("wrong", "restricted_wrong") else z["bearing"]
    if k in ("nodir", "counts", "silent", "restricted_silent"):
        direction = 0 * direction
    if k in ("silent", "restricted_silent"):
        base[:, :, 42:52] = 0
        np.testing.assert_array_equal(np.concatenate([base[:, :, :42], base[:, :, 52:]], 2), z["state"])
    unit = np.concatenate([base, direction, f.max(2)], -1)
    mask = np.broadcast_to(threat[:, None, :, None], (*f.shape[:3], 1))
    # Fold standardization preserves sign for both values of a live
    # indicator with nonzero support. Carry it separately in forward.
    e = np.concatenate([f, mask], -1)
    assert np.isfinite(unit).all() and np.isfinite(e).all()
    return tensor(unit.astype("f")), tensor(e.astype("f"))


class Listener(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(d, h, scale=1.0):
            return torch.nn.Parameter(torch.randn(n, d, h, device="cuda") * (scale / d**0.5))

        self.edge = weight(de - 1, 24)
        self.actor = weight(da, 32)
        self.pair = weight(24, 32)
        self.peer = weight(32, 32, 0.35)
        self.head = weight(32, 15, 0.3)
        self.identify = weight(24, 2, 0.4)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 1, 15, device="cuda"))
        self.offset = tensor(
            np.array([-2.2, 0.0, 1.0, -1.7, -1.1, -2.0, -1.0, -2.5, -2.2, -3.0, -3.2, -3.4, -3.5, -4.0, -7.0], "f")
        )

    def origin(self, representation, unit):
        return unit[..., 9, None]

    def forward(self, x, e):
        n, b = x.shape[:2]
        valid = e[..., -1] > 0
        msg = F.silu(e[..., :-1].reshape(n, b * 10, -1) @ self.edge)
        msg = F.dropout(msg, 0.12, self.training)
        value = msg.reshape(n, b * 2, 5, -1).masked_fill(~valid.reshape(n, b * 2, 5, 1), -1e4).amax(2)
        h = F.silu(x.flatten(1, 2) @ self.actor + value @ self.pair)
        peer = (h @ self.peer).reshape(n, b, 2, 32).flip(2).flatten(1, 2)
        representation = F.dropout(h + peer, 0.25, self.training)
        unit = (representation @ self.head).reshape(n, b, 2, 15) + self.bias + self.offset
        match = (msg @ self.identify).reshape(n, b, 2, 5, 2).masked_fill(~valid[..., None], -1e4)
        direct = (match[..., 1] + self.origin(representation, unit) - 1.4).flatten(-2)
        return unit[:, :, None], match[..., 0], F.pad(direct, (0, 1))


def objective(out, y, k):
    unit, selector, direct = out
    core = loss(unit, y[:, :, None, :, :7], k)
    pair = y[..., 7:]
    chosen = -(selector.log_softmax(-1) * pair).sum((2, 3))
    joint = direct.logsumexp(-1) - (pair.flatten(-2) * direct[..., :10]).sum(-1)
    return core + (chosen + 0.5 * joint).mean(1).sum()


def prediction(out):
    unit, selector, raw = out
    unit = unit.squeeze(2)
    choice = F.pad(torch.cat([unit[..., :1], unit[..., 8:]], -1), (0, 0, 0, 1)).softmax(2)[:, :, :2]
    first = choice[..., 0]
    contact, lead, miss, second, won, late, ret = unit[..., 1:8].sigmoid().unbind(-1)
    hit = first * contact
    ahead = hit * lead
    clean = ahead * (1 - won)
    down = (first - hit) * miss + (hit - ahead) * second + ahead * won
    tree = torch.stack([first, hit, ahead, clean, first * late, down, down * ret], -1)
    direct = raw.softmax(-1)[..., :10].reshape_as(selector)
    p = selector.softmax(-1)
    return torch.cat([tree, choice[..., 1:], p * hit[..., None], direct, p * clean[..., None]], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    y = tensor(np.concatenate([z["label"], z["weights"]], -1).astype("f"))
    valid = z["pos"][:, 2, 5:, 5] > 0
    for s in SPLIT:
        for k in MAIN + (TEST if s == "strict" else ()):
            start = time.monotonic()
            x, e = design(z, k)
            share = z[s][0].astype(float) @ valid / z[s][0].sum(1, keepdims=True)
            assert (share > 0.01).all() and (share < 0.99).all()
            preds = [fit((x, e, y), z[s], k, seed, Listener, objective, prediction) for seed in SEEDS]
            q = torch.stack(preds).mean(0).cpu().numpy()
            assert q.shape == (*y.shape[:2], 29) and np.isfinite(q).all() and q.min() >= 0
            assert (q[..., :14].sum(1) <= 1.00001).all()
            assert not (q[..., 14:19] * ~valid[:, None]).any()
            np.testing.assert_allclose(q[..., 14:19].sum(2), q[..., 1], atol=2e-7)
            np.testing.assert_allclose(q[..., 24:29].sum(2), q[..., 3], atol=2e-7)
            np.savez(path(s, k), r=z["r"], tick=z["tick"], pred=q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
