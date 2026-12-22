"""Iolite. Can the previous second help beyond projected pressure?

Each of 50 possible ordered edges attends over seven time intervals
using its current matchup representation as query. Alternate pressure
from teammates, view, actual damage and estimated combat readiness
are available through the read. Shot and step ranges are proximity
proxies. Randomize timing by clock or rotate identities among current
survivors, keeping the current model's other features untouched. Cross
check the original static model and separately train an equal-width
zero-history control. Wider reductions can change floating-point results.
Primary is delayed untraded death against the base hazard. Development.
"""

import numpy as np
from gapfresh16 import rotate
from iolitegrid16 import LAG, PREFIX
from iolitenet16 import OUT, SPLIT, Duel, F, load, prepare, read, store, target, tensor, torch, train

WIDTH = 32
MAIN = ("attend", "mean")
TEST = ("base", "shuffle", "peer", "silent", "motion", "recent", "distant", "no_view", "weak")


def path(s, k):
    return OUT / f"ioliteatt-{s}-{k}-local.npz"


def history(z):
    with np.load(PREFIX) as f:
        for c in ("tick", "r"):
            np.testing.assert_array_equal(z[c], f[c])
        pos, events, view, light, idx = [tensor(f[c]) for c in ("pos", "events", "view", "light", "index")]
    n = len(idx)
    p = pos[:, 1:]
    heading = torch.deg2rad(pos[..., 3])
    pitch = torch.deg2rad(pos[..., 4])
    gaze = torch.stack([heading.cos() * pitch.cos(), heading.sin() * pitch.cos(), -pitch.sin()], -1)
    side = tensor(np.arange(10) // 5)
    enemy = side[:, None] != side
    pos_eye = pos[..., :3].clone()
    pos_eye[..., 2] += 64 - 18 * pos[..., 11]
    delta = pos_eye[:, :, None] - pos_eye[:, :, :, None]
    r = delta.norm(dim=-1).clamp_min(1)
    dot = (delta * gaze[:, :, :, None]).sum(-1) / r
    aim = torch.exp(-torch.rad2deg(dot.clamp(-1, 1).acos()) / 18)
    now = aim[:, 1:]
    look = now * view
    # Incoming pressure on each shooter from other rivals at this time.
    inbound = look.transpose(2, 3) * enemy
    other = (inbound.sum(3, keepdim=True) - inbound).clamp(0, 1)
    motion = pos[:, 1:, :, :2] - pos[:, :-1, :, :2]
    dt = tensor(np.diff(LAG).astype("f"))[None, :, None] * 250 / 64
    speed = motion.norm(dim=-1) / dt
    align = (motion * gaze[:, 1:, :, :2]).sum(3) / dt
    d = r[:, 1:]
    step = events[:, :, None, :, 0] & (d <= 1100)
    gun = events[:, :, None, :, 1] & (d <= 2000)
    ready = (p[..., 8] > 0) & (p[..., 9] == 0) & (p[..., 14] <= 0)

    def expand(x):
        return x[..., None].expand_as(now)

    a = torch.stack(
        [
            expand(speed),
            expand(align),
            expand((heading[:, 1:] - heading[:, :-1]).sin()),
            expand(ready),
            expand(events[..., 2]),
            expand(events[..., 3]),
            light,
            view,
            now,
            now - aim[:, :-1],
            look,
            other,
            step,
            gun,
            step * now,
            gun * now,
        ],
        -1,
    )
    a = a.permute(0, 2, 3, 1, 4)
    slots = tensor(z["order"].reshape(n, 2, 5))
    v = slots[:, :, :, None]
    w = slots.flip(1)[:, :, None, :]
    a1 = a[idx[:, None, None, None], v, w]
    a2 = a[idx[:, None, None, None], w, v]
    u = torch.cat([a1, a2], -1)
    assert torch.isfinite(u).all()
    return u


def alter(z, a, k):
    n = len(a)
    live = z["pos"][:, 2, :, 5] > 0
    if k == "shuffle":
        order = np.random.default_rng(77).random((len(z["r"]), 7)).argsort(1)
        _, rev = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_inverse=True)
        a = a.gather(4, tensor(order[rev])[:, None, None, None, :, None].expand_as(a))
    elif k == "peer":
        peer = tensor(rotate(live).reshape(n, 2, 5) % 5)
        a = a.gather(2, peer[:, :, :, None, None, None].expand_as(a))
        a = a.gather(3, peer.flip(1)[:, :, None, :, None, None].expand_as(a))
    elif k == "base":
        return torch.zeros_like(a)
    else:
        a = a.clone()
    h = a.reshape(n, 2, 5, 5, 7, 2, 16)
    if k == "silent":
        h[..., 12:] = 0
    if k == "motion":
        h[..., 3:] = 0
    if k == "recent":
        h[..., :3, :, :] = 0
    if k == "distant":
        h[..., 3:, :, :] = 0
    if k == "no_view":
        h[..., 6:12] = 0
    ok = tensor(live.reshape(n, 2, 5))
    a *= (ok[..., None] & ok.flip(1)[:, :, None, :])[..., None, None]
    return a


class Memory(Duel):
    kind = "attend"

    def __init__(self, n, da, de):
        super().__init__(n, da, de - 7 * WIDTH)
        # Preserve dropout draws when disabling the new branch.
        with torch.random.fork_rng(devices=[0]):
            self.event = torch.nn.Parameter(torch.randn(n, WIDTH, 16, device="cuda") / WIDTH**0.5)
            self.query = torch.nn.Parameter(torch.randn(n, 32, 16, device="cuda") / 32**0.5)
            self.value = torch.nn.Parameter(torch.randn(n, 16, 32, device="cuda") * 0.06)
        self.bias_time = torch.nn.Parameter(torch.zeros(n, 1, 7, device="cuda"))

    def representation(self, x, e):
        n, b = x.shape[:2]
        h = super().representation(x, e[..., 7 * WIDTH :]).reshape(n, b * 50, 32)
        t = e[..., : 7 * WIDTH].reshape(n, b * 350, WIDTH)
        a = F.silu(t @ self.event).reshape(n, b * 50, 7, 16)
        if self.kind == "mean":
            pooled = a.mean(2)
        else:
            weight = ((h @ self.query)[:, :, None, :] * a).sum(-1) / 4 + self.bias_time
            pooled = (a * weight.softmax(-1)[..., None]).sum(2)
        scale = 0.25 if self.kind == "weak" else 1.0
        return (h + scale * (pooled @ self.value)).reshape(n, b * 10, 5, 32)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = load()
    y = target(z)
    a = history(z)
    x, e = prepare(z, "squad")
    guard = train((x, e, y), z, "strict", "hazard")
    np.testing.assert_array_equal(
        np.rint(guard * 65535).astype("u2"), np.rint(read(z, "strict", "hazard") * 65535).astype("u2")
    )
    print("prior exact", flush=True)
    for k in ("base",) + MAIN + TEST[1:]:
        Memory.kind = k
        u = alter(z, a, k)
        args = (x, torch.cat([u.flatten(4), e], -1), y)
        for s in SPLIT if k in MAIN else ("strict",):
            q = train(args, z, s, k, Memory)
            if k == "base":
                base = read(z, s, "hazard")
                print("base check", np.abs(q - base).max(), flush=True)
            store(z, path(s, k), q)
        del args, u


if __name__ == "__main__":
    main()
