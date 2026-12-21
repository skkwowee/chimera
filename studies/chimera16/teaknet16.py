"""Which side loses a player first and who recovers?

Train independently per outer fold. Predefined primary is Chain vs
Roster for winner Brier over all updated deaths, one vote per death.
Roster predicts with both sides' resources, clock, plant and casualties.
Chain uses the same win branch plus a learned offset indexed by net
casualties through death+128 or round end. First predict who dies next
and when (within 32 ticks or later), allowing nobody. Then predict
whether the fallen teammate's side loses more, both lose equally, or
the opposing side loses more given each possible first loss. Lower
within-side slot wins a tie, friendly first across sides. Marginalize
all branches at inference. Raw uses separate heads for onset and final
state with a direct actor correction to the win logit. Direct trains
only this winner. Flat shares the recovery model across onset times.

Every living actor has auxiliary predictions for shooting, taking and
dealing firearm damage, dying, early fire and taking damage before
shooting. Helpers additionally predict contact with the killer, trade,
surviving trade, linked death without trade, later contact and dying
before firing. Inputs end at Ebony's update. Only Friend variants are
for player review. Mask opposing resource totals, geometry and actor
features except public roster, side and killer flag. Never condition
predictions on later events. Spectator models may use both teams.

Controls keep dimensions and random draws. Wrong cycles sound across
living allies. Team uses their mean. Old repeats the first two bins in
place of the latest two. Motion substitutes an ally's displacement and
projected opening. Static drops movement and projected openings.
Reverse reverses sample order for historical status, possible sights,
acoustics and movement increments but keeps the latest kit and marker.
Latest repeats the current sample. Solo removes cross-player messages.
Kit keeps public roles and equipment. Shuffle permutes samples per
death, shared across players and histories with the same length.
Unseen omits the spectator-only pair geometry block. No_view removes
estimated visual contacts. Gun and Step each keep just one acoustic
channel. Extra controls run with --extra. Development only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from aldernet16 import SPLITS, folds
from estuarynet16 import DEVICE, SEEDS, tensor
from history16 import OUT, development
from sumacnet16 import standard
from teakbank16 import BANK, TASK
from torch import nn
from torch.nn import functional as F

MAIN = ("chain", "roster", "direct", "raw", "friend")
TEST = (
    "flat",
    "kit",
    "silent",
    "wrong",
    "team",
    "old",
    "motion",
    "static",
    "reverse",
    "latest",
    "solo",
    "friend_raw",
    "friend_silent",
    "friend_wrong",
    "friend_motion",
    "friend_gun",
    "friend_step",
)
EXTRA = (
    "shuffle",
    "gun",
    "step",
    "unseen",
    "no_view",
    "friend_shuffle",
    "friend_no_view",
    "friend_latest",
    "friend_static",
    "friend_team",
)
STEPS = 176
BATCH = 64


def path(s, key):
    return OUT / f"teaknet-{s}-{key}-local.npz"


def features(t, key):
    private = key.startswith("friend")
    name = key.removeprefix("friend_")
    live = t["live"]
    n = len(live)
    idx = np.arange(n)[:, None], t["peer"]
    resource = t["resource"].copy()
    if private:
        resource[:, 1] = 0
    z = np.c_[t["roster"], resource.reshape(n, -1)]
    # Keep one vector per player, in temporal order within each channel.
    b = t["base"].copy()
    sound = t["sound"].reshape(n, 2, 5, 2, 5).astype("f")
    if name == "wrong":
        sound = sound.reshape(n, 10, 2, 5)[idx]
    if name == "team":
        active = live.reshape(n, 2, 5, 1, 1)
        pooled = (sound * active).sum(2, keepdims=True) / active.sum(2, keepdims=True).clip(min=1)
        sound = np.broadcast_to(pooled, sound.shape)
    sound = sound.reshape(n, 10, 2, 5).copy()
    if name == "old":
        sound[..., -2:] = sound[..., -4:-2]
    if name in ("silent", "gun", "step"):
        sound[:, :, {"silent": slice(None), "gun": 0, "step": 1}[name]] = 0
    if name == "latest":
        sound[...] = sound[..., [-1]]
    if name == "reverse":
        sound = sound[..., ::-1]

    def shuffle(a):
        rng = np.random.default_rng(1618)
        order = rng.random((n, a.shape[2])).argsort(1)
        return np.take_along_axis(a, order[:, None, :, None], axis=2)

    if name == "shuffle":
        sound = shuffle(sound.swapaxes(2, 3)).swapaxes(2, 3)

    def seq(v, ticks=5):
        a = t[v].reshape(n, 10, ticks, -1)
        if name == "latest":
            a = np.repeat(a[:, :, [-1]], ticks, axis=2)
        if name == "reverse":
            a = a[:, :, ::-1]
        if name == "shuffle":
            a = shuffle(a)
        return a.reshape(n, 10, -1)

    view = seq("sight")
    hidden = seq("hidden")
    if private or name == "unseen":
        hidden = hidden * 0
    if name == "no_view":
        view = view * 0
        hidden = hidden.copy()
        hidden.reshape(n, 10, 5, -1)[:, :, :, :3] = 0
    move = np.concatenate([seq("motion", 4), t["path"]], 2)
    if name == "motion":
        move = move[idx]
    if name == "static":
        move = move * 0
    x = np.concatenate([b, t["near"], seq("stat"), view, hidden, move, sound.reshape(n, 10, 10)], axis=2)
    if name == "kit":
        x[:, :, b.shape[-1] :] = 0
    if private:
        x[:, 5:, :9] = 0
        x[:, 5:, 11:] = 0
        assert np.array_equal(x[:, 5:, 9], b[:, 5:, 9])
    x = np.pad(x, ((0, 0), (0, 0), (0, -x.shape[-1] % 8)))
    z = np.pad(z, ((0, 0), (0, -z.shape[1] % 8)))
    return tensor(x.astype("f")), tensor(z.astype("f"))


class Net(nn.Module):
    def __init__(self, n, w, r, key):
        super().__init__()

        def weight(i, j, scale=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (scale / i**0.5))

        def bias(k):
            return nn.Parameter(torch.zeros(n, 1, k, device=DEVICE))

        self.z = weight(r, 32)
        self.b = bias(32)
        self.win = weight(32, 1, 0.35)
        self.offset = bias(4)
        self.encoder = weight(w, 48, 1.15)
        self.c = bias(48)
        self.self0 = weight(48, 32)
        self.team = weight(48, 32, 0.4)
        self.other = weight(48, 32, 0.4)
        self.out = weight(32, 32, 0.32)
        self.d = bias(32)
        self.key = key
        self.raw = key in ("raw", "friend_raw")
        self.prior = tensor([-1.8, -2.4, -2.4, -2.5, -2.5, -2.8, -2.4, -3.2, -3.3, -3.4, -3.0, -3.3])
        self.open = tensor([-3.2, -2.5])
        self.mask = tensor([[1.7, -1.1, -1.7]] * 5 + [[-1.7, -1.1, 1.7]] * 5)
        self.bytime = tensor(np.array([0, 0] if key == "flat" else [0, 1]))
        self.direct = key in ("direct", "roster")

    def forward(self, x, z, live):
        m, n = z.shape[:2]
        base = F.silu(z @ self.z + self.b) @ self.win - 0.85
        if self.key == "roster":
            return base
        a = F.silu(x.flatten(1, 2) @ self.encoder + self.c)
        a = F.dropout(a, 0.25, self.training) * live.reshape(m, n * 10, 1)
        f = a @ self.self0
        if self.key != "solo":
            pool = a.view(m, n, 2, 5, 48).sum(3).view(m, n * 2, 48)
            msg = pool @ self.team + pool.view(m, n, 2, 48).flip(2).flatten(1, 2) @ self.other
            f = f + msg.repeat_interleave(5, 1)
        v = (F.silu(f) @ self.out + self.d).view(m, n, 10, 32)
        if self.raw or self.direct:
            base = base + 0.18 * (v[..., 0] * live).sum(-1, keepdim=True)
            if self.direct:
                return base
        opening = F.pad((v[..., 1:3] + self.open).masked_fill(~live[..., None], -1e4).flatten(2), (0, 1))
        actor = v[..., 3 : 3 + len(TASK)] + self.prior
        if self.raw:
            phase = (v[..., 15:19] * live[..., None]).sum(2) * 0.35 + tensor([1.0, -0.5, -1.3, -0.5])
            return base, opening, phase, actor
        branch = v[..., 19:25].unflatten(-1, (2, 3)).index_select(3, self.bytime)
        branch = branch + self.mask[:, None, :]
        return base + self.offset * 4, opening, branch.flatten(2, 3), actor


def fit(x, z, y, live, labels, split, key, seed):
    tr, te = split
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    n = len(tr)
    w = tensor(tr.astype("f"))
    zm, zs = standard(z, w)
    mu, sd = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    model = Net(n, x.shape[-1], z.shape[-1], key)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0045, weight_decay=0.15, fused=True)
    index = tensor(np.stack([rng.choice(np.flatnonzero(b), (STEPS, BATCH)) for b in tr]))
    aux = tensor(np.array([[1.0] * 12] * 5 + [[1.0] * 6 + [0.0] * 6] * 5, "f"))

    def run(k):
        return model(((x[k] - mu[:, :, None]) * sd[:, :, None]).clamp(-4, 4), ((z[k] - zm) * zs).clamp(-4, 4), live[k])

    def ce(raw, target):
        return -F.log_softmax(raw, -1).gather(-1, target[..., None]).squeeze(-1)

    for k in index.unbind(1):
        opt.zero_grad(set_to_none=True)
        out = run(k)
        start, end, won = y[k].unbind(-1)
        if model.direct:
            logit = out
            loss = 0
        else:
            base, p, q, actor = out
            if model.raw:
                logit = base
                phase = ce(q, end)
            else:
                logit = base.gather(2, end[..., None])
                cond = q.gather(2, start.clamp(max=19)[..., None, None].expand(-1, -1, 1, 3)).squeeze(2)
                phase = ce(cond, (end - 1).clamp(min=0)) * (start < 20)
            scale = live[k][..., None] * aux
            per = F.binary_cross_entropy_with_logits(actor, labels[k], reduction="none")
            loss = ce(p, start) + phase + 4 * (per * scale).sum((2, 3)) / scale.sum((2, 3))
        loss = loss + F.binary_cross_entropy_with_logits(logit.squeeze(-1), won.float(), reduction="none")
        loss.mean(1).sum().backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        valid = tensor(np.stack([np.resize(np.flatnonzero(t), m) for t in te]))
        keep = tensor(np.arange(m)[None] < te.sum(1)[:, None])
        result = []
        for k in valid.split(128, 1):
            out = run(k)
            if model.direct:
                result.append(out.sigmoid())
                continue
            base, p, q, actor = out
            p = p.softmax(-1)
            if model.raw:
                end = q.softmax(-1)
                win = base.sigmoid()
            else:
                end = torch.cat([p[..., 20:], (q.softmax(-1) * p[..., :20, None]).sum(2)], 2)
                win = (end * base.sigmoid()).sum(-1, keepdim=True)
            result.append(torch.cat([win, p, end, (actor.sigmoid() * live[k][..., None]).flatten(2)], 2))
        return torch.cat(result, 1)[keep][tensor(np.argsort(np.where(te)[1]))]


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", action="store_true")
    extra = parser.parse_args().extra
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    with np.load(BANK) as f:
        t = dict(f)
    d = development()[0]
    y = tensor(np.c_[t["start"], t["outcome"], t["won"]].astype(np.int64))
    labels = tensor(t["targets"])
    live = tensor(t["live"])
    for s in ("strict",) if extra else SPLITS:
        pair = folds(d, t["r"], s)
        for key in EXTRA if extra else MAIN + (TEST if s == "strict" else ()):
            ts = time.monotonic()
            x, z = features(t, key)
            p = torch.stack([fit(x, z, y, live, labels, pair, key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() >= 0 and p.max() <= 1
            if p.shape[1] > 1:
                np.testing.assert_allclose(p[:, 1:22].sum(1), 1, atol=1e-6)
                np.testing.assert_allclose(p[:, 22:26].sum(1), 1, atol=1e-6)
                assert not p[:, 1:21].reshape(-1, 10, 2)[~t["live"]].any()
            np.savez(path(s, key), e=t["e"], pred=p)
            print(s, key, round(time.monotonic() - ts, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
