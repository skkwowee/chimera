"""Elderberry. Player-relative control and survival at a gun kill.

At every active Dahlia clock, forecast the +32 tick turn and translation
of each living player and what happens to that player during ticks 33 to
128. Predict 15 postures plus unavailable and condition the four later
kill and survival outcomes on each posture. Evaluate the joint law of 61
outcomes by averaged per-clock Brier on players other than the killer.
Parallel fits postures and conditional-on-availability fates independently.
World uses map axes and removes bearing to killer, nearby teammate and
opponents. Other controls change route projections, directional action
packets and interactions. All holdouts are development.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from dahliagrid16 import grid
from dahlianet16 import DEVICE, OUT, REV, SEEDS, SPLITS, Exchange, K, V, fit, tensor
from dahlianet16 import inputs as original
from dahlianet16 import load as source
from elderberrybank16 import BANK, local, wrap
from gapfresh16 import rotate
from torch import nn
from torch.nn import functional as F

MAIN = ("relative", "parallel", "world")
TEST = ("counts", "wrongway", "delayed", "peer", "teamcue", "quiet", "still", "swap", "local", "nohistory", "nobearing")


def path(s, key):
    return OUT / f"elderberrynet-{s}-{key}-local.npz"


def load():
    z = source()
    with np.load(BANK) as f:
        np.testing.assert_array_equal(z["kills"], f["kills"])
        y = dict(f)
    x = grid(z)[:, :4]
    z["past"] = x
    z["packet"] = y["packet"]
    return z, y


def personal(z, key):
    packets = z["packet"].copy()
    if key == "counts":
        packets[:] = packets.sum(-1, keepdims=True)
    if key == "wrongway":
        packets = packets[..., [0, 3, 2, 1]]
    if key == "quiet":
        packets.fill(0)
    if key == "delayed":
        packets[:, :, 2:] = packets[:, :, :2]
        packets[:, :, :2] = 0
    if key == "peer":
        packets = packets[np.arange(len(packets))[:, None], rotate(z["live"])]
    if key == "teamcue":
        slots = packets * z["live"][..., None, None, None]
        packets = slots.reshape(len(slots), 2, 5, 4, 2, 4).max(2).repeat(5, axis=1)
    return packets.reshape(len(packets), 10, -1)


def build(z, key):
    # Remove the two undirected sound channels, replacing them with the
    # same events divided into bearings in the listener frame.
    base = "nosound" if key not in ("still", "swap") else key
    state = z
    if key in ("still", "swap"):
        sig = z["packets"].copy()
        sig[..., 4:] = 0
        state = dict(z, packets=sig)
    a, e, board, live, valid = original(state, base)
    x = z["past"]
    cur = x[:, 3]
    yaw = cur[:, :, 3]
    n = len(x)
    row = np.arange(n)[:, None]
    frame = yaw if key != "world" else np.zeros_like(yaw)
    parts = []
    for k in [0, 1, 2]:
        delta = cur - x[:, k]
        angle = wrap(delta[:, :, 3])
        disp = local(delta[:, :, :2], frame)
        parts.extend(
            [disp / 60, np.abs(disp) / 60, angle[..., None].clip(-90, 90) / 30, (delta[:, :, 4:5] / 10).clip(-3, 3)]
        )
    hist = np.concatenate(parts, 2)
    if key == "nohistory":
        hist.fill(0)

    def relation(src, dst):
        start = cur[:, src]
        where = cur[row, dst, :3] - start[:, :, :3]
        gap = np.linalg.norm(where, axis=-1).clip(1)
        axis = frame[:, src]
        ray = local(where, axis) / gap[..., None]
        heading = wrap(cur[row, dst, 3] - yaw[:, src])
        align = np.stack([np.cos(np.deg2rad(heading)), np.sin(np.deg2rad(heading)), np.exp(-gap / 650)], 2)
        change = where - (x[row, 1, dst, :3] - x[:, 1, src, :3])
        vec = local(change, axis)
        features = np.concatenate([ray, align, vec / 100, ray * align[:, :, 2:]], 2)
        if key in ("world", "nobearing"):
            features.fill(0)
        return features

    slot = np.arange(10)
    same = (slot[:, None] // 5 == slot // 5) & (slot[:, None] != slot)
    cost = np.linalg.norm(cur[:, :, None, :3] - cur[:, None, :, :3], axis=-1)
    eligible = same & z["live"][:, None, :]
    mate = np.where(eligible, cost, np.inf).argmin(2)
    link = relation(slot, mate) * eligible.any(2)[..., None]
    ally = np.concatenate([relation(slot, z["i"][:, None]), link], 2)
    edge = relation(V, K)
    pack = personal(z, key)
    extra = np.concatenate([hist, ally, pack], 2).astype("f")
    more = np.concatenate([edge, edge[:, REV]], 2).astype("f")
    return torch.cat([a, tensor(extra)], -1), torch.cat([e, tensor(more)], -1), board, live, valid


class Response(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)

        def weight(i, j):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * 0.08)

        self.action = weight(24, 16)
        self.angle = weight(32, 1)
        self.fate = weight(24, 4)
        self.shift = nn.Parameter(torch.zeros(n, 1, 1, 15, 4, device=DEVICE))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        act = (a @ self.action).view(n, m, 10, 16)
        line = (h @ self.angle).view(n, m, 50).masked_fill(~op, -1e4)
        aim = F.pad(line.reshape(n, m, 10, 5) - 3.2, (0, 1))
        fate = (a @ self.fate).view(n, m, 10, 1, 4)
        logits = fate + self.shift * (0 if self.key == "parallel" else 7)
        return act, logits, aim, core[1], core[2]

    def loss(self, out, y, actor, hit, live, op):
        act, law, aim, unit, win = out
        choice, ending, target, first = actor.unbind(-1)

        def ce(x, k):
            return -x.log_softmax(-1).gather(-1, k[..., None]).squeeze(-1)

        use = law.gather(-2, choice.clamp_max(14)[..., None, None].expand(*choice.shape, 1, 4)).squeeze(-2)
        risk = ce(use, ending.clamp_max(3)) * (choice < 15)
        nextlaw = ce(act, choice) + risk + 0.48 * ce(aim, target) + 0.42 * ce(unit[..., 3:6], first)
        aux = F.binary_cross_entropy_with_logits(unit[..., :3] - 2, hit.float(), reduction="none").sum(-1)
        value = F.binary_cross_entropy_with_logits(win, y.float(), reduction="none")
        return (((nextlaw + 0.26 * aux) * live).sum(2) + 0.42 * value).mean(1).sum()

    def predict(self, out, offset, live, op):
        act, law, aim, unit, win = out
        joint = act.softmax(-1)[..., :15, None] * law.softmax(-1)
        data = torch.cat(
            [joint.flatten(-2), aim.softmax(-1), unit[..., 3:6].softmax(-1), (unit[..., :3] - 2).sigmoid()], -1
        )
        return torch.cat([(data * live[..., None]).flatten(2), win.sigmoid()[..., None]], -1)


def run(models, tests, model, destination, make, more=None, width=721):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    y = tensor(z["frame"].win.to_numpy(int, copy=True))
    actor = tensor(np.stack([v[k] for k in ("action", "state", "aim", "first")], -1))
    outcome = tensor(np.stack([z[k] <= 128 for k in ("first", "frag", "lost")], -1))
    if more is not None:
        actor = torch.cat([actor, tensor(more(z, v))], -1)
    target = y, actor, outcome
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in models + (tests if s == "strict" else ()):
            now = time.monotonic()
            args = make(z, key)
            p = (
                torch.stack([fit(args, target, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            idx = np.flatnonzero(te.any(0))
            assert p.shape == (len(idx), width) and np.isfinite(p).all() and p.min() >= 0
            q = p[:, :720].reshape(-1, 10, 72)
            assert not q[~z["live"][idx]].any()
            assert q[:, :, :60].sum(-1).max() < 1.000002
            for l, h in ((60, 66), (66, 69)):
                np.testing.assert_allclose(q[:, :, l:h].sum(-1), z["live"][idx], atol=2e-6)
            np.savez(destination(s, key), kills=z["kills"][idx], idx=idx, pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, Response, path, build)
