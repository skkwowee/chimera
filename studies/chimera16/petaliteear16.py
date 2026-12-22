"""Petalite. Which players are exposed using friendly reports alone?

Eight 125ms bins ending at the read. Estimate a report from a step
within 1100 units or a shot within 2000, vetoing same-type friendly
emissions within range including self. Approximate positions at bin
start. Pool anonymous bearings relative to the listener's gaze then,
at mid-read and now. Screen is a current forward static ray excluding
smoke and flash. No enemy identity, hidden coordinates or enemy gear
in the network. Public opponent counts, own-team equipment, movement,
approach to nearer and farther sites and pair geometry are available.
Team context assumes shared telemetry. Demo estimates only, not
evidence of hearing, recognition or communication. Development.

Primary first late unassisted Brier vs assigning only the step block
to the next live teammate. Wrong controls reassign features during
fitting and inference. Score only live slots with a living ally.
"""

import numpy as np
from anatasebank16 import load, tracks
from gapfresh16 import rotate
from petalitenet16 import OUT, F, run, tensor, torch

MAIN = ("ears", "wrong", "mute")
TEST = ("gun", "step", "old", "noeye", "flat", "alone", "quiet", "none", "counts", "direct")


def path(s, k):
    return OUT / f"petaliteear-{s}-{k}-local.npz"


def screen(rays, order, flash):
    # Benitoite stores both directions with axes [first side, second
    # side]. Put the observer first BEFORE pooling across targets.
    v = rays.astype("f")
    clear = (v[..., 0] > 0) & (v[..., 1] == 0) & (v[..., 2] > 0.09)
    by_viewer = np.concatenate([clear[:, 0].any(2), clear[:, 1].any(1)], 1)
    return by_viewer[np.arange(len(order))[:, None], order] & (flash <= 0)


def history(z, b):
    e, log = load()
    index = {(r, c): i for i, (r, c) in enumerate(zip(e["r"], e["tick"], strict=True))}
    u = b["u"]
    n = len(u)
    r, t = z["r"][u], z["tick"][u]
    q = [index[a, c - 32] for a, c in zip(r, t, strict=True)]
    x = tracks(e)[q, :8]
    # Available snapshots are -64,-48,-40,-32,-24,-16,-8,0.
    frame = x[:, [0, 0, 1, 2, 3, 4, 5, 6]]
    carry = z["order"][u]
    row = np.arange(n)[:, None]
    np.testing.assert_array_equal(x[:, 7], z["pos"][u, 2][row, carry])
    team = np.arange(10) // 5
    same = team[:, None] == team
    diff = frame[:, :, None, :, :3] - frame[:, :, :, None, :3]
    dist = np.linalg.norm(diff, axis=-1)
    aim = np.arctan2(diff[..., 1], diff[..., 0])
    watch = np.cos(aim - np.deg2rad(frame[:, :, :, None, 3]))
    final = np.cos(aim - np.deg2rad(x[:, 7, None, :, None, 3]))
    old = np.cos(aim - np.deg2rad(x[:, 3, None, :, None, 3]))
    valid = (frame[:, :, :, None, 5] > 0) & (frame[:, :, None, :, 5] > 0)
    rr, tt, src, _, gun, kind, _ = log.astype("i8").T
    clock = (
        (r[:, None, None].astype("i8") * 10 + np.arange(10)) * 10**7
        + t[:, None, None]
        - 8 * np.arange(7, -1, -1)[None, :, None]
    )
    nodes = []
    for ok, radius in ((kind == 3, 1100), ((kind == 2) & (gun == 1), 2000)):
        select = ok & (src >= 0)
        seq = np.sort((rr[select] * 10 + src[select]) * 10**7 + tt[select])
        report = np.searchsorted(seq, clock + 1) > np.searchsorted(seq, clock - 7)
        close = report[:, :, None, :] & (dist <= radius) & valid
        hear = close & ~same & ~(close & same).any(-1, keepdims=True)

        def summary(section, hear=hear):
            p = hear[:, section]
            a = p.any(-1)

            def peak(v):
                return (p * v[:, section]).max((1, 3))

            return np.stack(
                [
                    a.sum(1) / 4,
                    a.any(1),
                    peak(watch),
                    peak(-watch),
                    peak(final),
                    peak(-final),
                    peak(final - watch),
                    peak(watch - final),
                    peak(final - old),
                    peak(old - final),
                ],
                -1,
            )

        nodes.append((summary(slice(4, 8)), summary(slice(0, 4))))
    visible = screen(z["matrix"][u, :, :, :, 0], carry, x[:, 7, :, 14])
    return x, nodes, visible


def design(z, b, k):
    if "audio" not in z:
        z["audio"] = history(z, b)
    x, nodes, eye = z["audio"]
    u = b["u"]
    live = b["live"]
    n = len(u)
    row = np.arange(n)[:, None]
    order = z["order"][u]
    now = x[:, 7]
    old = x[:, 5]
    ary = []
    for i, (recent, prior) in enumerate(nodes):
        a = prior if k == "old" else recent
        if (i == 0 and k == "wrong") or k == "flat":
            a = a[row, rotate(live)]
        if k == "counts":
            a = np.concatenate([a[..., :2], a[..., 2:] * 0], 2)
        if k in ("mute", "none") or (i == 0 and k == "gun") or (i == 1 and k == "step"):
            a = a * 0
        ary.append(a)
    if k in ("noeye", "none"):
        eye = eye * 0
    hp = now[..., 5] / 100
    speed = np.linalg.norm(now[..., :2] - old[..., :2], axis=-1) / 64
    turn = np.deg2rad(now[..., 3] - old[..., 3])
    change = (old[..., 5] - now[..., 5]) / 100
    reports = z["reports"][u][row, order]
    if k == "quiet":
        reports = reports * 0
    near = z["main"][u][row, order][:, :, 3]
    far = z["alt"][u][row, order][:, :, 3]
    count = live.reshape(n, 2, 5).sum(2)[:, ::-1].repeat(5, axis=1)
    attrs = np.stack(
        np.broadcast_arrays(
            hp,
            now[..., 6] / 100,
            now[..., 7] / 5000,
            now[..., 8] > 0,
            now[..., 9] > 0,
            now[..., 14] > 0,
            now[..., 11],
            speed,
            np.sin(turn),
            np.cos(turn),
            change,
            eye,
            np.minimum(near, far) / 2000,
            np.maximum(near, far) / 2000,
            z["time"][u, None] / 100,
            count / 5,
            np.arange(10) < 5,
            z["initiator"][u, None] == np.arange(10),
        ),
        2,
    )
    a = np.concatenate([attrs, reports, z["items"][u][row, order], *ary, live[..., None]], 2) * live[..., None]
    p = now.reshape(n, 2, 5, -1)
    prior = old.reshape(n, 2, 5, -1)
    ok = live.reshape(n, 2, 5)
    delta = p[:, :, :, None, :3] - p[:, :, None, :, :3]
    d = np.linalg.norm(delta, axis=-1)
    unit = delta / d.clip(1)[..., None]
    vel = (p[..., :3] - prior[..., :3]) / 64

    def axis(a):
        yaw = np.deg2rad(a[..., 3])
        return np.stack([np.cos(yaw), np.sin(yaw)], -1)

    dot = (unit[..., :2] * axis(p)[:, :, None]).sum(-1)
    movement = (unit * vel[:, :, None]).sum(-1)
    align = (axis(p)[:, :, None] * axis(p)[:, :, :, None]).sum(-1)
    valid = ok[:, :, :, None] & ok[:, :, None, :] & ~np.eye(5, dtype=bool)
    e = np.stack([np.exp(-d / 600), d / 2500, d < 400, movement, dot, align, valid], -1) * valid[..., None]
    if k == "alone":
        e *= 0
    return tensor(a.reshape(n, 2, 5, -1).astype("f")), tensor(e.astype("f"))


class Ear(torch.nn.Module):
    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.node = weight(da, 32)
        self.peer = weight(da, 24, 0.65)
        self.pair = weight(de - 1, 24, 0.65)
        self.join = weight(56, 32)
        self.head = weight(32, 13, 0.4)
        self.offset = tensor(np.array([-1, -3, -1, -2, -2, -4, -3, -5, -1, 0.4, -2, -2, -1], "f"))
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 13, device="cuda"))

    def forward(self, x, e):
        n, b = x.shape[:2]
        raw = x.reshape(n, b * 10, -1)
        h = F.silu(raw @ self.node)
        peer = (raw @ self.peer).reshape(n, b, 2, 1, 5, 24)
        pair = (e[..., :-1].reshape(n, b * 50, -1) @ self.pair).reshape(n, b, 2, 5, 5, 24)
        other = (F.silu(peer + pair) * (e[..., -1:] > 0)).sum(4).reshape(n, b * 10, 24)
        both = F.silu(torch.cat([h, other], -1) @ self.join)
        p = F.dropout(both, 0.2, self.training) @ self.head + self.offset + self.bias
        return p.reshape(n, b, 10, 13).masked_fill(x[..., -1:].reshape(n, b, 10, 1) <= 0, -1e4)


def target(b):
    y = b["y"]
    return np.concatenate(
        [y, y[..., [0, 3]], (y[..., 1] & ~y[..., 3])[..., None], (y[..., 1] & y[..., 3])[..., None], y[..., 5, None]],
        -1,
    )


def objective(q, y, _):
    risk = torch.cat(
        [torch.ones_like(y[..., :9]), y[..., 0:1], y[..., 0:1] - y[..., 3:4], y[..., 3:4], y[..., 1:2]], -1
    )
    loss = F.softplus(q) * risk - y * q
    if Ear.kind == "direct":
        loss = loss[..., :8]
    return loss.sum((2, 3)).mean(1).sum()


def decode(q):
    p = q.sigmoid()
    hit, lag, early, late, live = p[..., 8:].unbind(-1)
    yes = hit * ((1 - lag) * early + lag * late)
    return torch.stack(
        [hit, yes, hit - yes, hit * lag, hit * lag * (1 - late), yes * live, p[..., 6], p[..., 7], p[..., 4]], -1
    )


def output(b, s, k, q):
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Ear, target, objective, decode, MAIN, TEST, design, output)
