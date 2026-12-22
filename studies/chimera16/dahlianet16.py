"""Dahlia. At each active development gun kill, predict the next one.

All active Camellia clocks, including after planting. The first opposing
gun damage in 1..128 ticks has 50 directed pairs in each of two bins
(1..63 or 64..128), plus no unique first event. The same law describes
the next opposing gun kill. Integrate over damage, timing and both roles
to name the next gun killer and victim. Parallel learns the same targets
independently. Primary strict summed Brier on the full next kill law.
Inputs stop at the original kill. Ties across directed pairs are null.
All ten demo slots retain real team order. Features omit the round end
except for determining that the round is still live at the forecast.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from camelliacue16 import OUT, ground, read
from dahliabank16 import BANK, REV, K, V
from gapfresh16 import rotate
from torch import nn
from torch.nn import functional as F
from willowfinnet16 import DEVICE, SEEDS, Exchange, fit, tensor

SPLITS = ("strict", "teams", "maps", "extra")
MAIN = ("chain", "parallel", "solo")
TEST = ("still", "swap", "nosound", "old", "wrong", "team", "local", "untimed", "noaction", "noweapon")


def path(s, key):
    return OUT / f"dahlianet-{s}-{key}-local.npz"


def observations(z, horizon=128):
    with np.load(OUT / "popfire-local.npz") as f:
        events = f["events"]
    n = len(z["r"])
    labels = np.full((n, 3), 100)
    lag = np.full((n, 3), 129)
    first = np.full((n, 10), 129)
    frag = first.copy()
    lost = first.copy()
    packets = np.zeros((n, 10, 2, 6), "f")
    damage = np.zeros((n, 50, 2), "f")
    lo, hi = np.searchsorted(events[:, 0], [z["r"], z["r"] + 1])
    for j, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, tick, a, b, w, k, hp = events[l:h].T
        dt = tick - z["tick"][j]
        duel = (a >= 0) & (b >= 0) & (a // 5 != b // 5) & (w > 0)
        hit = duel & (hp > 0) & (k == 0)
        kill = duel & (k == 1)
        personal = kill & ((a == z["i"][j]) | (b == z["i"][j]))
        edge = a * 5 + b % 5
        later = (dt > 0) & (dt <= horizon)
        for m, flag in enumerate((hit, kill, personal)):
            use = later & flag
            if use.any():
                at = dt[use].min()
                lag[j, m] = at
                p = edge[use & (dt == at)]
                if (p == p[0]).all():
                    labels[j, m] = p[0] + 50 * (at >= 64)
        for u, flag, idx in [(first, hit, a), (first, hit, b), (frag, kill, a), (lost, (k == 1) & (b >= 0), b)]:
            sel = later & flag
            np.minimum.at(u[j], idx[sel], dt[sel])
        pre = (dt <= 0) & (dt > -16) & (a >= 0)
        bin = (dt + 15) // 8
        step = pre & (k == 3)
        shot = pre & (k == 2) & (w > 0)
        for m, (flag, who) in enumerate(((shot, a), (step, a), (pre & hit, a), (pre & hit, b))):
            packets[j, who[flag], bin[flag], m] = 1
        mask = pre & hit
        np.add.at(damage[j], (edge[mask], bin[mask]), hp[mask] / 100)
        fire = shot | step
        if fire.any():
            origin = a[fire]
            old, now = z["x"][j, :, :, :3]
            pos = now + (now - old) * dt[fire, None, None] / 16
            dist = np.linalg.norm(pos - pos[np.arange(len(pos)), origin, None], axis=2)
            near = (dist <= np.where(shot[fire, None], 2000, 1100)) & (np.arange(10) != origin[:, None])
            peer = near & (origin[:, None] // 5 == np.arange(10) // 5)
            idx = bin[fire, None] * 20 + 2 * np.arange(10) + shot[fire, None]
            report = (np.bincount(idx[near], minlength=40) > 0) & (np.bincount(idx[peer], minlength=40) == 0)
            packets[j, :, :, 4:] = report.reshape(2, 10, 2).transpose(1, 0, 2)
    if horizon == 128:
        np.testing.assert_array_equal(lag[:, 2], z["when"])
        np.testing.assert_array_equal(labels[:, 2] < 100, z["helper"] >= 0)
    live = z["x"][:, 1, :, 5] > 0
    for m in range(3):
        ii = z["active"] & (labels[:, m] < 100)
        code = labels[ii, m] % 50
        assert live[ii, V[code]].all() and live[ii, K[code]].all()
    z.update(packets=packets, damage=damage, live=live, marks=labels, lag=lag, first=first, frag=frag, lost=lost)
    z["plant"] = z["x"][:, 1, :, 13].max(1) > 0
    return z


def load():
    z = observations(read())
    ground(z)
    with np.load(BANK) as f:
        np.testing.assert_array_equal(f["kills"], z["kills"])
        z["routes"] = f["routes"]
    with np.load(OUT / "islegrid-local.npz") as f:
        ix = np.searchsorted(f["r"], z["r"])
        z["test"] = {s: f[s + "_test"][:, ix] for s in SPLITS}
    return z


def inputs(z, key):
    live = z["live"]
    peer = rotate(live)
    row = np.arange(len(live))[:, None]
    prev, x = z["x"].transpose(1, 0, 2, 3)
    diff = x[:, :, :5] - prev[:, :, :5]
    g = z["geom"][:, 1]
    route = z["routes"].copy()
    if key == "still":
        route.fill(0)
    if key == "solo":
        route[..., 6:] = 0
    if key == "swap":
        route = route[row, 5 * V + peer[:, K] % 5]
    sig = z["packets"].copy()
    if key == "old":
        sig[:, :, 1] = sig[:, :, 0]
        sig[:, :, 0] = 0
    if key == "nosound":
        sig[..., 4:] = 0
    if key == "noaction":
        sig.fill(0)
    if key == "wrong":
        sig[..., 4:] = sig[row, peer, ..., 4:]
    if key == "team":
        sig[..., 4:] = (
            ((sig[..., 4:]).reshape(len(live), 2, 5, 2, 2) * live.reshape(-1, 2, 5, 1, 1)).max(2).repeat(5, 1)
        )
    side = np.broadcast_to(np.arange(10) // 5, live.shape)
    gun = z["weapon"][:, 1]
    weapon = np.stack(
        [
            gun != "",
            gun == "awp",
            np.isin(gun, ["glock", "usp_silencer", "deagle", "p250", "tec9", "fiveseven", "elite"]),
            np.isin(gun, ["ak47", "m4a1", "m4a1_silencer", "galilar", "famas"]),
            z["helmet"][:, 1],
        ],
        -1,
    )
    if key == "noweapon":
        weapon.fill(False)
    source = np.arange(10) == z["i"][:, None]
    a = np.concatenate(
        [
            side[..., None],
            source[..., None],
            (side == z["i"][:, None] // 5)[..., None],
            x[:, :, :3] / 2000,
            x[:, :, 5:9] / [100, 100, 5000, 30],
            x[:, :, 9:15],
            weapon,
            diff[:, :, :3] / 60,
            np.sin(np.deg2rad(diff[:, :, 3:])),
            np.cos(np.deg2rad(diff[:, :, 3:])),
            sig.reshape(len(x), 10, -1),
        ],
        2,
    )
    geo = g[:, V, K]
    pair = np.concatenate(
        [geo, geo - z["geom"][:, 0, V, K], z["damage"] * (key != "noaction"), route.reshape(len(x), 50, -1)], 2
    )
    pair = np.concatenate([pair, pair[:, REV]], 2)
    roster = live.reshape(-1, 2, 5).sum(2)
    board = np.c_[z["seconds"] / 100, z["plant"], roster, z["i"] < 5]
    return tuple(tensor(np.asarray(v, dtype="f")) for v in (a, pair, board)) + (
        tensor(live),
        tensor(live[:, V] & live[:, K]),
    )


class Round(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.stage = nn.Parameter(torch.randn(n, 32, 6, device=DEVICE) * 0.07)
        src = np.tile(V, 2)
        dst = np.tile(K, 2)

        def shared(x, y):
            return x[:, None] == y

        rel = np.select(
            [
                shared(src, src) & shared(dst, dst),
                shared(src, dst) & shared(dst, src),
                shared(src, src),
                shared(dst, dst),
                shared(src, dst),
                shared(dst, src),
            ],
            [1, 2, 3, 4, 5, 6],
            default=0,
        )
        clock = np.arange(100) // 50
        base = rel if key == "untimed" else rel + 7 * (clock[:, None] * 2 + clock)
        code = np.pad(base, ((0, 1), (0, 0)), constant_values=28)
        self.code = tensor(code)
        start = np.array([0, 4.4, 1.8, 0.7, 1, 0.5, 0.5] * 4 + [-5.0], "f")
        if key != "untimed":
            start[14:21] = -12
        if key == "parallel":
            start *= 0
        self.init = tensor(start)
        self.bias = nn.Parameter(torch.zeros(n, 29, device=DEVICE))

    def forward(self, x, e, z, live, op, offset):
        core, h, _ = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        a = (h @ self.stage).view(n, m, 50, 3, 2).permute(0, 1, 3, 4, 2)
        a = (a - 4.4).masked_fill(~op[:, :, None, None, :], -1e4).flatten(-2)
        hp = F.pad(a[:, :, 0], (0, 1)).log_softmax(-1)
        select = offset[..., 1:]
        valid = (select.index_select(2, self.dv) + select.index_select(2, self.dk)) > 0
        personal = F.pad(a[:, :, 2].masked_fill(~valid.repeat(1, 1, 2), -1e4), (0, 1)).log_softmax(-1)
        return hp, a[:, :, 1], personal, core[1], core[2]

    def shift(self):
        return (self.init + self.bias * (0 if self.key == "parallel" else 9))[:, self.code]

    def loss(self, out, y, actor, hit, live, op):
        hp, k, personal, unit, win = out
        mark, end, other, team = y.unbind(2)
        bias = self.shift()[torch.arange(len(y), device=DEVICE)[:, None], mark]
        law = F.pad(k + bias, (0, 1)).log_softmax(-1)

        def ce(q, r):
            return -q.gather(-1, r[..., None]).squeeze(-1)

        aux = F.binary_cross_entropy_with_logits(unit[..., :3] - 2, actor.float(), reduction="none").sum(-1)
        value = F.binary_cross_entropy_with_logits(win, team.float(), reduction="none")
        return (
            (ce(law, end) + 0.65 * ce(hp, mark) + 0.72 * ce(personal, other) + 0.24 * (aux * live).sum(2) + 0.3 * value)
            .mean(1)
            .sum()
        )

    def predict(self, out, offset, live, op):
        hp, k, personal, unit, win = out
        shift = self.shift()
        dist = 0
        mass = hp.exp()
        for u in range(0, 101, 16):
            logits = k.unsqueeze(2) + shift[:, None, u : u + 16]
            dist = dist + (F.pad(logits, (0, 1)).softmax(-1) * mass[:, :, u : u + 16, None]).sum(2)
        return torch.cat(
            [
                mass,
                dist,
                personal.exp(),
                ((unit[..., :3] - 2).sigmoid() * live[..., None]).flatten(2),
                win.sigmoid()[..., None],
            ],
            -1,
        )


def run(builder, models, checks, destination, make):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = builder()
    y = tensor(np.c_[z["marks"], z["frame"].win.to_numpy(int)])
    actor = tensor(np.stack([z[k] <= 128 for k in ("first", "frag", "lost")], -1))
    target = y, actor, actor
    print("full", z["active"].sum(), "next", ((z["marks"][:, 1] < 100) & z["active"]).sum(), flush=True)
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        force = np.c_[np.zeros(len(z["i"])), z["i"][:, None] == np.arange(10)].astype("f")
        prior = tensor(force).unsqueeze(0).expand(len(tr), -1, -1)
        for key in models + (checks if s == "strict" else ()):
            now = time.monotonic()
            args = make(z, key)
            p = (
                torch.stack([fit(args, target, prior, (tr, te), key, seed, model_type=Round) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            idx = np.flatnonzero(te.any(0))
            assert p.shape == (len(idx), 334) and np.isfinite(p).all() and p.min() >= 0
            q = p[:, :303].reshape(-1, 3, 101)
            np.testing.assert_allclose(q.sum(-1), 1, atol=2e-6)
            assert not q[:, :, :100].reshape(-1, 3, 2, 50).transpose(0, 3, 1, 2)[~args[4].cpu().numpy()[idx]].any()
            np.savez(destination(s, key), kills=z["kills"][idx], idx=idx, pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(load, MAIN, TEST, path, inputs)
