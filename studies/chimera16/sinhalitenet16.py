"""Sinhalite. Who can answer the killer and live through it?

Use the ten-player Fight representation plus directed relationships
to the killer and the death marker. Train all living players on
movement and survival, and each live opponent of the still-living
killer on gun exchanges in the next three seconds. Forecast clean
damage through a contact, outgoing-first and survival chain or directly.
Primary strict first clock summed clean Brier with vs without specific
killer and marker geometry. Development, spectator only.
"""

import time

import numpy as np
from danburitenet16 import SEEDS, SPLIT, F, Shared, add, fit, input_data, load, prepare, tensor, torch
from gapfresh16 import rotate
from sinhalitebank16 import FILE, OUT

MAIN = ("answer", "blank", "still")
TEST = ("copy", "body", "focus", "silent", "rotate", "inactive", "veil", "alone", "pause", "freeze", "direct")


def path(s, k):
    return OUT / f"sinhalitenet-{s}-{k}-local.npz"


def relations(z, b, mode):
    u = b["u"]
    n = len(u)
    row = np.arange(n)[:, None]
    order = z["order"][u]
    x = z["pos"][u]
    live = b["live"]
    peer = rotate(live)
    killer = b["k"]
    old = x[:, 1][row, order]
    now = x[:, 2][row, order]
    hero = now[np.arange(n), killer]
    pos = now[..., :3]
    velocity = pos - old[..., :3]

    def relative(point):
        diff = point[:, None] - pos
        dist = np.linalg.norm(diff, axis=2)
        unit = diff / dist.clip(1)[..., None]

        def face(a):
            yaw, pitch = np.deg2rad(a[..., 3:5]).transpose(2, 0, 1)
            look = np.stack([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)], -1)
            return (look * unit).sum(-1)

        align = face(now)
        near = np.exp(-dist / 450)
        shift = (velocity * unit).sum(-1) / 64
        if mode == "pause":
            shift *= 0
        return np.stack(
            [
                near,
                dist.clip(max=3000) / 1500,
                dist < 120,
                dist < 300,
                diff[..., 2].clip(-200, 200) / 100,
                align,
                align > 0.95,
                align - face(old) if mode != "pause" else align * 0,
                shift,
                near * shift,
            ],
            -1,
        )

    body = relative(b["marker"])
    aim = relative(hero[:, :3])
    ray = z["matrix"][u].astype("f")
    # Both incoming and outgoing rays to the active killer.
    key = z["order"][u, b["k"]]
    pair = np.arange(10)[None] % 5
    a = ray[row, key[:, None] // 5, key[:, None] % 5, pair]
    d = ray[row, 1 - key[:, None] // 5, pair, key[:, None] % 5]

    def pressure(v):
        light, smoke, angle = v.transpose(3, 0, 1, 2)
        if mode == "veil":
            smoke *= 0
        line = light * (1 - smoke)
        return np.concatenate([line, line * angle], -1)

    edge = np.concatenate([aim, pressure(a), pressure(d)], -1)
    if mode in ("still", "pause"):
        for start in range(aim.shape[2], edge.shape[2], 6):
            edge[..., start : start + 6] = edge[..., start : start + 1]
    edge *= b["eligible"][..., None]
    if mode in ("blank", "focus"):
        body *= 0
    if mode in ("blank", "body"):
        edge *= 0
    if mode == "copy":
        body, edge = body[row, peer], edge[row, peer]
    flags = np.stack(
        np.broadcast_arrays(
            b["known"][:, None], b["opened"][:, None], b["ally"], np.arange(10) == killer[:, None], b["eligible"]
        ),
        -1,
    )
    return np.concatenate([edge, body, flags], -1).astype("f") * live[..., None]


class Answer(Shared):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.actor = torch.nn.Parameter(torch.randn(n, 24, 24, device="cuda") * 0.2)
        self.team = torch.nn.Parameter(torch.randn(n, 32, 48, device="cuda") * 0.08)
        self.risk = torch.nn.Parameter(torch.randn(n, 24, 13, device="cuda") * 0.08)
        self.personal = torch.nn.Parameter(torch.zeros(n, 1, 13, device="cuda"))
        self.start = tensor(np.array([-1, -3, -3, -3, -2, -2, -3, -3, 1, -2, -1.5, 0, 0], "f"))

    def people(self, x, e):
        h, full, live = self.hidden(x, e)
        n, b = x.shape[:2]
        person = (h.reshape(n, b * 20, 24) @ self.actor).reshape(n, b, 2, 2, 5, 24)
        team = (full @ self.team).reshape(n, b, 2, 2, 1, 24)
        return F.silu(person + team).mean(2).reshape(n, b * 10, 24), live[:, :, 0]

    def forward(self, x, e):
        a, live = self.people(x, e)
        n, b = x.shape[:2]
        risk = F.dropout(a, 0.15, self.training) @ self.risk + self.personal + self.start
        return risk.reshape(n, b, 10, 13).masked_fill(~live, -1e4)


def target(b):
    y = b["y"]
    other = b["eligible"]
    fight = y[..., 4] | y[..., 5]
    first = (b["give"] < b["take"]) & other
    tasks = np.concatenate([y, np.stack([fight, first, y[..., 7]], 2)], 2)
    mask = np.broadcast_to(b["live"][..., None], tasks.shape).copy()
    mask[..., 4:8] = other[..., None]
    mask[..., 10:] = np.stack([other, fight, first], 2)
    assert not (tasks & ~mask).any()
    return np.concatenate([tasks, mask], -1)


def objective(q, y, _):
    tasks, mask = y.split(13, -1)
    loss = F.softplus(q) * mask - q * tasks
    if Answer.kind == "direct":
        loss = loss[..., :10]
    return loss.sum((2, 3)).mean(1).sum()


def decode(q):
    p = q.sigmoid()
    return torch.cat([p[..., :10], p[..., 10:].cumprod(-1)], -1)


def output(b, s, k, q):
    q[:, :, 4:8] *= b["eligible"][..., None]
    q[:, :, 10:] *= b["eligible"][..., None]
    assert not (q * (~b["live"])[..., None]).any()
    assert (np.diff(q[..., 10:], axis=-1) <= 1e-6).all()
    np.savez(path(s, k), u=b["u"], pred=q)


def design(z, bank, k, base):
    inputs = prepare(z, k) if k in ("rotate", "still", "veil", "inactive", "alone") else base
    x, e = input_data(z, bank["u"], k, inputs)
    return x, torch.cat([e, tensor(relations(z, bank, k))], -1)


def run(model, loss, forecast, main, test, target, output, short=False):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = add(load())
    with np.load(FILE) as f:
        bank = dict(f)
    u = bank["u"]
    goal = tensor(target(bank).astype("f"))
    base = prepare(z, "squad")
    for k in main + test:
        model.kind = k
        args = (*design(z, bank, k, base), goal)
        for s in SPLIT if k in main else ("strict",):
            start = time.monotonic()
            length = "short" if short or k == "short" else "long"
            q = torch.stack([fit(args, z[s][..., u], length, seed, model, loss, forecast) for seed in SEEDS]).mean(0)
            q = q.cpu().numpy()
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1.000001
            output(bank, s, k, q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(Answer, objective, decode, MAIN, TEST, target, output)
