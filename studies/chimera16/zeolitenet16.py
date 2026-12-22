"""Zeolite. Which members of a team start firing and who hurts whom?

Use Yarrow's development pause half a second after the kill. For each
team forecast the exact set of players discharging a gun on ticks
+1..63. Forecast the team's first opposing firearm damage in +1..320,
including early vs later, shooter and opponent or none, then the
seven conversion, trade and survival outcomes through a further
two seconds, like Xenotime. Distinct directed hits tied on the first
tick count as none. The opposing team can act throughout. Fit across
all pauses, then sum over every possible set of shooters at test time.

Squad uses a per-player propensity, a learned team count adjustment,
and pair hazard offsets by count and personal firing status. For early
damage the logit prior on a non-firing actor is seven units lower.
Count drops all personal offsets. Parallel uses the same firing
supervision but no set-dependent hazards. Solo drops team count
adjustments. Primary strict Brier on 25 named pairs plus null after
a first second free of friendly fire against any target (including
misses). Here quiet means no firearm discharge by the attacking side,
without any restriction on their opponents. Compare Squad to Parallel.
All spectator features stop at the pause.
"""

import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from yarrownet16 import DEVICE, OUT, SEEDS, SPLITS, K, Reaction, V, fit, inputs, load, tensor

MAIN = ("squad", "parallel", "count")
TEST = ("solo", "free", "quiet", "peer", "teamcue", "still", "wrong", "delayed")
BITS = 2 ** np.arange(5)
SETS = ((np.arange(32)[:, None] & BITS) > 0).astype("f")
SIZE = SETS.sum(1).astype(int)


def path(s, key):
    return OUT / f"zeolitenet-{s}-{key}-local.npz"


def targets(z):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    n = len(z["i"])
    shot = np.full((n, 10), 321)
    code = np.full((n, 2), 350)
    lag = np.full((n, 2), 321)
    activity = lag.copy()
    lo, hi = np.searchsorted(ev[:, 0], [z["r"], z["r"] + 1])
    for j in np.flatnonzero(z["active"]):
        _, tick, x, y, w, k, hp = ev[lo[j] : hi[j]].T
        dt = tick - z["tick"][j]
        gun = (x >= 0) & (w > 0) & (dt > 0)
        fire = gun & (k == 2) & (dt <= 320)
        np.minimum.at(shot[j], x[fire], dt[fire])
        duel = gun & (y >= 0) & (x // 5 != y // 5)
        hit = duel & (k == 0) & (hp > 0) & (dt <= 320)
        for side in range(2):
            own = x // 5 == side
            ok = hit & own
            activity[j, side] = dt[hit | (fire & own)].min(initial=321)
            if not ok.any():
                continue
            u = dt[ok].min()
            lag[j, side] = u
            edge = np.unique(5 * x[ok & (dt == u)] + y[ok & (dt == u)] % 5)
            if len(edge) != 1:
                continue
            e = edge.item()
            a, b = V[e], K[e]
            assert z["live"][j, a] and z["live"][j, b]
            death = (dt >= u) & (dt <= u + 128) & (k == 1)
            lost = death & (y == a)
            conv = death & (y == b) & duel
            solo = conv & (x == a)
            traded = solo.any() and (lost & duel).any() and dt[solo].min() < dt[lost].min()
            fate = 6 if traded else 2 * int(conv.any()) + 2 * int(solo.any()) + int(lost.any())
            code[j, side] = (25 * int(u >= 64) + e % 25) * 7 + fate
    pattern = (shot.reshape(n, 2, 5) < 64) @ BITS
    early = code < 175
    mismatches = early & (np.take_along_axis(shot.reshape(n, 2, 5), (code // 35 % 5)[:, :, None], 2)[:, :, 0] >= 64)
    assert not ((shot < 64) & ~z["live"]).any()
    print(
        "counts",
        np.bincount(SIZE[pattern[z["active"]]].ravel()),
        "phase",
        np.bincount(code[z["active"]].ravel() // 175),
        "mismatch",
        mismatches.sum(),
        flush=True,
    )
    return dict(shot=shot, lag=lag, code=code, pattern=pattern, activity=activity)


def labels(z, v, t):
    return tensor(z["frame"].win.to_numpy(int, copy=True)), tensor(t["pattern"]), tensor(t["code"])


class Squad(Reaction):
    def __init__(self, n, da, de, dz, key):
        super().__init__(n, da, de, dz, key)
        self.prop = nn.Parameter(torch.randn(n, 24, 1, device=DEVICE) * 0.065)
        self.size = nn.Parameter(torch.randn(n, 24, 6, device=DEVICE) * 0.025)
        self.delta = nn.Parameter(torch.zeros(n, 12, device=DEVICE))
        self.sets = tensor(SETS)
        self.count = tensor(SIZE)
        on = np.repeat(SETS[:, None, :, None], 5, 3).reshape(32, 1, 25)
        own = (on > 0) & (key not in ("count", "parallel"))
        groups = 4 * np.arange(2)[None, :, None] + 2 * own + (SIZE[:, None, None] >= 2)
        groups = np.where(SIZE[:, None, None] == 0, 8 + np.arange(2)[None, :, None], groups)
        self.index = tensor(groups.flatten())
        self.penalty = tensor(
            (-7 * (1 - on) * np.array([1, 0], "f")[None, :, None] * (key not in ("free", "count", "parallel"))).astype(
                "f"
            )
        )

    def forward(self, x, e, z, live, op, offset):
        core, h, a = self.encode(x, e, z, live, op, offset)
        n, m = live.shape[:2]
        raw = (h @ self.pairing).view(n, m, 2, 25, 2, 2, 8)[:, :, :, :, :, 0].transpose(3, 4)
        onset = (raw[..., 0] - 3.9).masked_fill(~op.view(n, m, 2, 1, 25), -1.0e4)
        fate = (raw[..., 1:] + self.last).log_softmax(-1)
        unit = (a @ self.prop).view(n, m, 2, 5) - 1.4
        unit = unit.masked_fill(~live.view(n, m, 2, 5), -1.0e4)
        size = (a @ self.size).view(n, m, 2, 5, 6).sum(3)
        scores = unit @ self.sets.T + size.index_select(-1, self.count) * (self.key != "solo")
        law = scores.log_softmax(-1)
        bias = self.delta.index_select(1, self.index).view(n, 1, 1, 32, 2, 25)
        adjust = bias * (10 * (self.key != "parallel")) + self.penalty
        return law, onset, adjust, fate, core[2]

    def loss(self, out, y, actor, hit, live, op):
        law, onset, adjust, fate, value = out

        def pick(q, j):
            return q.gather(-1, j[..., None]).squeeze(-1)

        j = actor[..., None, None, None].expand(*actor.shape, 1, 2, 25)
        shift = adjust.expand(*actor.shape, 32, 2, 25).gather(3, j).squeeze(3)
        p = F.pad((onset + shift).flatten(-2), (0, 1)).log_softmax(-1)
        lp = pick(law, actor) + pick(p, hit // 7) + (hit < 350) * pick(fate.flatten(3), hit.clamp_max(349))
        win = F.binary_cross_entropy_with_logits(value, y.float(), reduction="none")
        return (-lp.sum(2) + 0.4 * win).mean(1).sum()

    def predict(self, out, offset, live, op):
        law, onset, adjust, fate, value = out
        p = F.pad((onset.unsqueeze(3) + adjust).flatten(-2), (0, 1)).softmax(-1)
        joint = law.exp()[..., None] * p
        group = torch.stack([joint[:, :, :, self.count == k].sum(3) for k in range(6)], 3)
        prob = group[..., :50, None] * fate.exp().flatten(3, 4).unsqueeze(3)
        parts = torch.cat([prob.flatten(-2), group[..., 50:]], -1)
        on = self.sets.repeat_interleave(5, 1).repeat(1, 2)
        shooter = (joint[..., :50] * on).sum(3)
        return torch.cat([parts.flatten(2), law.exp().flatten(2), shooter.flatten(2), value.sigmoid()[..., None]], -1)


def run(models, tests, dest, model, build=inputs, make_task=labels):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z, v = load()
    t = targets(z)
    labels = make_task(z, v, t)
    for s in SPLITS:
        tr, te = (z[k][s] & z["active"] for k in ("train", "test"))
        assert not (tr & te).any() and te.sum(0).max() == 1
        prior = tensor(np.zeros((len(tr), len(z["i"]), 1), "f"))
        for key in models + (tests if s == "strict" else ()):
            now = time.monotonic()
            args = build(z, key)
            pred = (
                torch.stack([fit(args, labels, prior, (tr, te), key, seed, model_type=model) for seed in SEEDS])
                .mean(0)
                .cpu()
                .numpy()
            )
            i = np.flatnonzero(te.any(0))
            assert pred.shape == (len(i), 4377) and pred.min() >= 0 and np.isfinite(pred).all()
            p = pred[:, :4212].reshape(-1, 2, 6, 351)
            np.testing.assert_allclose(p.sum((2, 3)), 1.0, atol=2.0e-6)
            prob = pred[:, 4212:4276].reshape(-1, 2, 32)
            np.testing.assert_allclose(prob.sum(2), 1.0, atol=2.0e-6)
            edges = p[:, :, :, :350].reshape(-1, 2, 6, 2, 25, 7).sum((2, 3, 5)).reshape(-1, 50)
            assert not edges[~(z["live"][i][:, V] & z["live"][i][:, K])].any()
            np.savez(dest(s, key), kills=z["kills"][i], idx=i, pred=pred)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    run(MAIN, TEST, path, Squad)
