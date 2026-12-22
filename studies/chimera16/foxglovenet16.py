"""Foxglove. Will a moving player slow, carry on or redirect?

Predict planar speed and heading in the last 125 ms before half a
second, with a separate class for no live sample. Then predict opposing
gun damage dealt, gun kill and all-cause death in ticks 33 to 128.
Forecast all actors from data through the gun kill only. Exclude the
original killer for the primary evaluation. Parallel separates motion
from subsequent damage and fate. Momentum features use speeds, heading
changes and their thresholds on the same past samples as Elderberry.
Development only. No intent or movement key labels are available.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from dahliagrid16 import OFF, grid
from elderberrynet16 import DEVICE, OUT, SEEDS, SPLITS, Exchange, build, fit, tensor
from elderberrynet16 import load as source
from gapfresh16 import rotate
from torch import nn
from torch.nn import functional as F

MAIN = ("chain", "parallel", "plain")
TEST = ("peer", "still", "swap", "quiet", "teamcue", "delayed", "counts", "nobearing", "misplace", "local")


def path(s, key):
    return OUT / f"foxglovenet-{s}-{key}-local.npz"


def speed(v):
    return np.linalg.norm(v, axis=-1)


def cosine(v, u):
    return ((v * u).sum(-1) / (speed(v) * speed(u)).clip(1)).clip(-1, 1)


def load():
    z, v = source()
    x = grid(z)
    assert tuple(OFF[[2, 3, 6, 7]]) == (-8, 0, 24, 32)
    start = (x[:, 3, :, :2] - x[:, 2, :, :2]) * 8
    end = (x[:, 7, :, :2] - x[:, 6, :, :2]) * 8
    ok = v["action"] < 15
    drive = speed(start) >= 120
    slow = speed(end) < 70
    change = cosine(start, end) < 0.5
    move = np.select([~ok, slow, ~drive, change], [4, 0, 3, 2], default=1)
    hp = v["duel"].reshape(-1, 10, 5).min(2)
    endstate = (hp <= 128) * 1 + (v["kill"] <= 128) * 2 + (v["death"] <= 128) * 4
    v.update(drive=drive, start=speed(start), end=speed(end), move=move, endstate=endstate, hp=hp)
    return z, v


def inputs(z, key):
    a, e, b, live, op = build(z, key)
    x = z["past"][:, :, :, :2]
    v0, v1, v2 = (np.diff(x, axis=1) * np.array([4, 8, 8], "f")[None, :, None, None]).transpose(1, 0, 2, 3)
    features = []
    for h, v in ((v0, v1), (v1, v2)):
        c = cosine(h, v)
        features.extend(
            [
                speed(h) / 180,
                speed(v) / 180,
                (speed(v) - speed(h)) / 130,
                speed(v - h) / 180,
                c,
                speed(v) < 70,
                speed(v) >= 120,
                c < 0.5,
            ]
        )
    aux = np.stack(features, -1).astype("f").clip(-3, 3)
    if key == "plain":
        aux.fill(0)
    if key == "misplace":
        aux = aux[np.arange(len(x))[:, None], rotate(z["live"])]
    return torch.cat([a, tensor(aux)], -1), e, b, live, op


class Motion(Exchange):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)

        def weight(i, j):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * 0.08)

        self.act = weight(24, 5)
        self.angle = weight(32, 1)
        self.fate = weight(24, 8)
        self.shift = nn.Parameter(torch.zeros(n, 1, 1, 4, 8, device=DEVICE))

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        act = (a @ self.act).view(n, m, 10, 5)
        line = (h @ self.angle).view(n, m, 50).masked_fill(~op, -1e4)
        aim = F.pad(line.reshape(n, m, 10, 5) - 3.2, (0, 1))
        fate = (a @ self.fate).view(n, m, 10, 1, 8)
        logits = fate + self.shift * (0 if self.key == "parallel" else 7)
        return act, logits, aim, core[1], core[2]

    def loss(self, out, y, actor, hit, live, op):
        act, law, aim, unit, win = out
        choice, ending, target, first = actor.unbind(-1)

        def ce(x, k):
            return -x.log_softmax(-1).gather(-1, k[..., None]).squeeze(-1)

        use = law.gather(-2, choice.clamp_max(3)[..., None, None].expand(*choice.shape, 1, 8)).squeeze(-2)
        risk = ce(use, ending) * (choice < 4)
        nextlaw = ce(act, choice) + risk + 0.48 * ce(aim, target) + 0.42 * ce(unit[..., 3:6], first)
        aux = F.binary_cross_entropy_with_logits(unit[..., :3] - 2, hit.float(), reduction="none").sum(-1)
        value = F.binary_cross_entropy_with_logits(win, y.float(), reduction="none")
        return (((nextlaw + 0.26 * aux) * live).sum(2) + 0.42 * value).mean(1).sum()

    def predict(self, out, offset, live, op):
        act, law, aim, unit, win = out
        joint = act.softmax(-1)[..., :4, None] * law.softmax(-1)
        data = torch.cat(
            [joint.flatten(-2), aim.softmax(-1), unit[..., 3:6].softmax(-1), (unit[..., :3] - 2).sigmoid()], -1
        )
        return torch.cat([(data * live[..., None]).flatten(2), win.sigmoid()[..., None]], -1)


def run(models, tests, model, destination, make, more=None, width=441):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    y = tensor(z["frame"].win.to_numpy(int, copy=True))
    actor = tensor(np.stack([v[k] for k in ("move", "endstate", "aim", "first")], -1))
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
            q = p[:, :440].reshape(-1, 10, 44)
            assert not q[~z["live"][idx]].any()
            assert q[:, :, :32].sum(-1).max() < 1.000002
            for l, h in ((32, 38), (38, 41)):
                np.testing.assert_allclose(q[:, :, l:h].sum(-1), z["live"][idx], atol=2e-6)
            np.savez(destination(s, key), kills=z["kills"][idx], idx=idx, pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, Motion, path, inputs)
