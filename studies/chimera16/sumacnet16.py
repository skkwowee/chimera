"""Forecast how a squad responds to one death. GPU, development only.

The unit is one teammate death in Beech's population. For each remaining
helper, predict first firearm HP exchange with that killer before anyone
else, early (1..32 ticks) or later and in which direction. No exchange is
a competing event. Follow through death+128 or round end. At first delay
ties use the lowest helper slot, damage in both directions counts as a
helper hit. For each hypothetical first exchange model a joint law of
another helper exchanging with the killer, whether a trade occurs and
by whom, and whether the first helper lives. Another helper can join on
the very same tick. A first helper may die to an unrelated opponent.

Predict the round given each possible end using a separate small roster
network and shared outcome offsets. No first or later outcome selects a
prediction. At inference sum across all hypothesized first helpers,
times, directions and ends. Only assumed friendly observations are used.
No spectator positions used as inputs outside estimated friendly vision.
Raw competes for first exchange and predicts final states in parallel.
Flat drops timing and direction in the conditional layer. Direct trains
the roster network alone. Match and Priced both add a learned sum
of helper contributions to its win logit. Only Priced adds branch
offsets. Only uses all helper features without action supervision.
Stages first predicts whether two or more helpers exchange damage,
then who trades conditional on that count and whether the first
helper dies conditional on both outcomes. All settings use the same random draws. Each
held series and map has independent parameters in the strict panel.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from aldernet16 import SPLITS, augment, extension, features, folds
from beechview16 import sample
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT
from torch import nn
from torch.nn import functional as F

MAIN = ("chain", "raw", "flat", "direct")
TEST = (
    "kit",
    "silent",
    "wrong",
    "team",
    "latest",
    "stale",
    "motion",
    "lag",
    "static",
    "far",
    "no_time",
    "no_direction",
    "blindfold",
)
EXTRA = ("match", "priced", "only", "stages", "solo")
EXCHECK = ("stages_flat", "stages_solo", "stages_wrong", "stages_silent")
STEPS = 184
BATCH = 64


def path(s, key):
    return OUT / f"sumacnet-{s}-{key}-local.npz"


def labels(t):
    _, k, g, num = np.unique(t["e"], return_index=True, return_inverse=True, return_counts=True)
    assert np.all(t["e"][k][g] == t["e"]) and np.all(t["won"][k][g] == t["won"])
    virtual = k[:, None] + np.arange(4)
    live = np.arange(4) < num[:, None]
    loc = np.where(live, virtual, k[:, None])
    assert np.all(t["i"][loc][live] == t["i"])
    delay = np.minimum(t["answer"], t["from_killer"])
    orders = np.where(live, delay[loc], 999)
    who = orders.argmin(1)
    pos = k + who
    dt = delay[pos]
    link = dt < 999
    direction = t["answer"][pos] > t["from_killer"][pos]
    start = np.where(link, 4 * who + 2 * (dt > 32) + direction, 16)
    multi = (orders < 999).sum(1) > 1
    trade = np.bincount(g, t["trade"])
    assert (trade <= 1).all() and (trade <= link).all()
    reply = np.where(t["trade"][pos], 1, 2 * trade).astype(int)
    assert (multi[reply == 2]).all()
    end = np.where(link, 1 + t["dead"][pos] + 2 * reply + 4 * multi, 0)
    np.testing.assert_array_equal(end >= 5, multi)
    np.testing.assert_array_equal(np.isin(end, [3, 4, 7, 8, 9, 10]), trade)
    return k, loc, live, np.column_stack([start, end, t["won"][k]]).astype(np.int64)


def roster(t, k, loc, live, m, extra):
    # Shared public and squad state from the same initial observation.
    def total(name):
        return (t[name][loc] * live).sum(1)

    sides, life = extra[:2]
    own = t["allies"][k]
    other = t["foes"][k]
    x = np.c_[
        own,
        other,
        own - other,
        own == 1,
        other == 1,
        t["j"][k] < 5,
        total("hp") / 100,
        total("ready"),
        total("flash"),
        total("active"),
        total("seen"),
        m[k, 5],
        m[k, 20],
        m[k, 7],
        sides[k],
        life[k],
    ]
    return np.pad(x, ((0, 0), (0, (-x.shape[1]) % 8))).astype("f")


class Group(nn.Module):
    def __init__(self, n, width, zwidth, key):
        super().__init__()

        def weight(i, j, scale):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * scale / (i**0.5))

        def bias(size):
            return nn.Parameter(torch.zeros(n, 1, size, device=DEVICE))

        self.key = key
        self.a = weight(width, 48, 1.1)
        self.b = weight(48, 32, 1.0)
        self.pool = weight(48, 32, 0.55)
        self.out = weight(32, 56, 0.35)
        self.c = bias(48)
        self.d = bias(56)
        self.z = weight(zwidth, 24, 1.0)
        self.base = bias(24)
        self.w = weight(24, 1, 0.35)
        self.price = bias(11)
        self.start = tensor([-3.1, -3.5, -2.7, -3.0])
        self.end = tensor([0.0, 0.0, 0.3, -1.5, -1.6, -0.9, -1.7, -3.3, -1.4, -1.3])
        self.shared = tensor(
            np.array({"flat": [0] * 4, "no_time": [0, 1, 0, 1], "no_direction": [0, 0, 2, 2]}.get(key, [0, 1, 2, 3]))
        )
        self.multi = tensor(np.arange(10) >= 4)

    def forward(self, x, live, z):
        n, m = z.shape[:2]
        base = F.silu(z @ self.z + self.base) @ self.w - 0.8
        if self.key == "direct":
            return None, None, base
        a = F.silu(x.flatten(1, 2) @ self.a + self.c)
        a = F.dropout(a, 0.25, self.training) * live.reshape(n, m * 4, 1)
        v = a @ self.b
        if self.key not in ("solo", "stages_solo"):
            team = a.view(n, m, 4, 48).sum(2) @ self.pool
            v = v + team.repeat_interleave(4, dim=1)
        out = (F.silu(v) @ self.out + self.d).view(n, m, 4, 56)
        if self.key in ("priced", "match", "only"):
            base = base + 0.35 * (out[..., 54] * live).sum(2, keepdim=True)
            if self.key == "only":
                return None, None, base
        logit = out[..., :4] + self.start
        start = F.pad(logit.masked_fill(~live.unsqueeze(-1), -1e4).flatten(2), (0, 1))
        fixed = out[..., 4:14] + self.end
        one = (live.sum(2) == 1)[..., None]
        if self.key == "raw":
            # Unconditional outcome logits assigned to each candidate helper.
            joint = (fixed - 2.0).masked_fill(~live.unsqueeze(-1) | (one & self.multi).unsqueeze(2), -1e4)
            end = F.pad(torch.logsumexp(joint, 2), (1, 0))
            return start, end, base
        branch = out[..., 14:54].reshape(n, m, 4, 4, 10)
        if self.key in ("flat", "no_direction", "no_time"):
            branch = branch.index_select(3, self.shared)
        if self.key.startswith("stages"):
            if self.key == "stages_flat":
                branch = branch[:, :, :, :1].expand(-1, -1, -1, 4, -1)
            scores = (out[..., 4:14].unsqueeze(3) + branch).flatten(2, 3)
            second = (scores[..., 0] - 1.7).masked_fill(one, -1e4)
            solo = scores[..., 1:3].log_softmax(-1) + F.logsigmoid(-second[..., None])
            many = scores[..., 3:6].log_softmax(-1) + F.logsigmoid(second[..., None])
            # First helper's survival depends on trading and on support.
            risk = scores[..., 6:10]
            death = torch.stack([risk[..., 0], risk[..., 1] - 1.7, risk[..., 2], risk[..., 1] - 1.7, risk[..., 3]], -1)
            logs = F.logsigmoid(torch.stack([-death, death], -1))
            end = (torch.cat([solo, many], -1).unsqueeze(-1) + logs).flatten(3)
        else:
            end = (fixed.unsqueeze(3) + branch).flatten(2, 3)
        end = end.masked_fill((one & self.multi).unsqueeze(2), -1e4)
        price = self.price * 0 if self.key == "match" else self.price
        return start, end, base + 3 * price


def standard(x, w):
    w = w / w.sum(1, keepdim=True)
    mean = w @ x
    scale = (w @ (x * x) - mean.square()).clamp_min(0.01).rsqrt()
    return mean[:, None], scale[:, None]


def fit(data, key, seed):
    x, z, live, truth, split = data
    tr, te = split
    n = len(tr)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    idx = tensor(np.stack([rng.choice(np.flatnonzero(b), (STEPS, BATCH)) for b in tr]))
    w = tensor(tr.astype("f"))
    zm, zs = standard(z, w)
    mu, sigma = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    model = Group(n, x.shape[-1], z.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.14, fused=True)

    def run(b):
        return model(
            ((x[b] - mu[:, :, None]) * sigma[:, :, None]).clamp(-4, 4), live[b], ((z[b] - zm) * zs).clamp(-4, 4)
        )

    def ce(raw, target):
        return -F.log_softmax(raw, -1).gather(-1, target.unsqueeze(-1)).squeeze(-1)

    for b in idx.unbind(1):
        opt.zero_grad(set_to_none=True)
        start, end, win = run(b)
        first, result, won = truth[b].unbind(2)
        if key in ("direct", "only"):
            action = 0
        elif key == "raw":
            action = ce(start, first) + ce(end, result)
        else:
            given = end.gather(2, first.clamp_max(15)[..., None, None].expand(-1, -1, 1, 10)).squeeze(2)
            win = win.gather(2, result[..., None])
            action = ce(start, first) + ce(given, (result - 1).clamp_min(0)) * (first < 16)
        loss = action + F.binary_cross_entropy_with_logits(win.squeeze(2), won.float(), reduction="none")
        loss.mean(1).sum().backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        pick = tensor(np.stack([np.resize(np.flatnonzero(a), m) for a in te]))
        valid = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        parts = []
        for b in pick.split(192, 1):
            start, end, win = run(b)
            if key in ("direct", "only"):
                parts.append(win.sigmoid())
                continue
            first = start.softmax(-1)
            q = end.softmax(-1)
            if key == "raw":
                parts.append(torch.cat([first, q, win.sigmoid()], 2))
                continue
            joint = first[:, :, :16, None] * q
            final = torch.cat([first[:, :, 16:], joint.sum(2)], 2)
            v = (final * win.sigmoid()).sum(2, keepdim=True)
            parts.append(torch.cat([first, final, v, joint.flatten(2)], 2))
        return torch.cat(parts, 1)[valid][tensor(np.argsort(np.where(te)[1]))]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--key", choices=MAIN + TEST + EXTRA + EXCHECK)
    parser.add_argument("--extension", action="store_true")
    args = parser.parse_args()
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    d, a, t, m, f, h, _, _ = sample()
    k, loc, alive, y = labels(t)
    ext = extension(d, a, t)
    z = tensor(roster(t, k, loc, alive, m, ext))
    live, truth = tensor(alive), tensor(y)
    for s in SPLITS:
        split = folds(d, t["r"][k], s)
        base = () if args.extension else MAIN + (TEST if s == "strict" else ())
        for key in base + EXTRA + (EXCHECK if s == "strict" else ()):
            if args.key and args.key != key:
                continue
            start = time.monotonic()
            alt = {"blindfold": "no_aim"}.get(key, key.removeprefix("stages_"))
            v = features(a, t, m, f, h, alt)
            tag = {"kit": "roster", "static": "roster", "motion": "far", "blindfold": "roster", "lag": "roster"}.get(
                key, key
            )
            x = tensor(augment(v, ext, tag)[loc])
            data = x, z, live, truth, split
            p = torch.stack([fit(data, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert (p >= 0).all() and (p <= 1.000001).all() and np.isfinite(p).all()
            if key not in ("direct", "only"):
                np.testing.assert_allclose(p[:, :17].sum(1), 1.0, atol=1e-6)
                np.testing.assert_allclose(p[:, 17:28].sum(1), 1.0, atol=1e-6)
                assert not p[:, :16].reshape(-1, 4, 4)[~alive].any()
                assert not p[alive.sum(1) == 1, 22:28].any()
            if key not in ("direct", "raw", "only"):
                joint = p[:, 29:].reshape(-1, 16, 10)
                np.testing.assert_allclose(joint.sum(2), p[:, :16], atol=1e-6)
                np.testing.assert_allclose(joint.sum(1), p[:, 18:28], atol=1e-6)
            np.savez(path(s, key), e=t["e"][k], r=t["r"][k], pred=p)
            print(s, key, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
