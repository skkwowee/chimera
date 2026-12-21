"""Race to trade the next gun kill or let the opener strike twice.

For each of 100 possible opening pairs and times, mask the first victim.
For any remaining helper H and opener A, factor the two reciprocal
second-kill logits into one contest mass and a conditional direction.
Modify their sum and the conditional direction separately. Use a query
from the opener, a key for this particular helper, and estimates of
whether the opening kill also caused the first gun damage by tick 192.
The latter is a joint label including time, never observed at inference.
The extra contrast loss is evaluated on observed fast reciprocal contests
in training. Predict by summing over Birch first-kill probabilities.

Direct fits Larch with identical new input channels. Duel skips the
first-damage loss and its interaction. Full uses all three additions.
Pose repeats the latest sample of the new pair features. Other controls
follow Spruce. Flat hides the first time in Larch. Detached leaves off
the kill and damage hazard losses. All inputs are spectator proxies.
The Given archive is retrospective only. Development folds only.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
import time

import numpy as np
import torch
from birchnet16 import MAIN as BIRCH
from birchnet16 import path as birth
from estuarynet16 import DEVICE, SEEDS, tensor
from havennet16 import pack
from history16 import OUT
from keelnet16 import SPLITS, scheme
from larchnet16 import SIZE, STEPS, Relay, truth
from shoalgrid16 import REV
from sprucegrid16 import GRID
from sprucenet16 import tokens
from torch.nn import functional as F
from umberscore16 import replace
from valenet16 import design as previous
from valenet16 import first, inputs

MAIN = ("full", "direct", "duel")
TEST = ("pose", "team", "lag", "wrong", "still", "quiet", "blank", "flat", "no_bonus", "detached")


def path(split, key):
    return OUT / f"beechnet-{split}-{key}-local.npz"


def opening(split, r):
    p = first(split, r)
    v = []
    for k in BIRCH:
        with np.load(birth(split, k)) as f:
            np.testing.assert_array_equal(r, f["r"])
            v.append(f["p260"].astype(float))
    return 0.5 * (p + replace(p, np.mean(v, 0).reshape(len(p), 2, 2, 50).sum(2)))


def immediate(z):
    a, h = z["pos"][:, :2].T
    first, when = z["delay"][:, :2].T
    return (a < 50) & (a == h) & (first == when) & (first <= 192)


class Contest(Relay):
    def __init__(self, n, width, key):
        super().__init__(n, width, key)
        self.rev = tensor(REV)
        self.bonus = key not in ("direct", "no_bonus")
        self.pulse = key not in ("direct", "duel")
        self.kind = tensor(np.array([0.5, -0.9], "f"))

    def next(self, q, k, i, t, live):
        logits, down = super().next(q, k, i, t, live)
        tag = torch.ones_like(t) if self.key == "flat" else t
        self.touch = q[..., 46:48].gather(-1, tag[..., None]).squeeze(-1) + self.kind[tag]
        if self.key == "direct":
            return logits, down
        # Each helper in the second race faces one of two outcomes.
        # Preserve an independent competition for each relative time bin.
        same, dies = self.grade[i][..., 1:].unbind(-1)
        raw = logits[..., :100].reshape(*i.shape, 50, 2)
        flip = raw[:, :, self.rev]
        pool = torch.logaddexp(raw, flip)
        inc = k[..., 38:40]
        inc = (inc + inc[:, self.rev]) * 0.5
        tilt = k[..., 40:42]
        tilt = tilt - tilt[:, self.rev]
        sign = (same - dies)[..., None]
        scale = self.touch.sigmoid()[..., None] - 0.5
        bonus = q[..., 42:44] + scale * q[..., 44:46] * self.pulse
        delta = tilt[:, None] + sign * bonus[:, :, None]
        # Antisymmetric direction term keeps both directions normalized.
        changed = pool + inc[:, None] + F.logsigmoid(raw - flip + delta)
        out = torch.where((sign != 0) & (raw > -1e3), changed, raw)
        return F.pad(out.flatten(-2), (0, 1)), down


def one(data, key, seed):
    (tr, te, x, active, mu, scale, y, _), labels, importance, instant = data
    ix, t, second, first, residual, which, fallen = labels
    torch.manual_seed(seed)
    n = len(tr)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    row = tensor(np.arange(n))[:, None]
    local = tensor(np.arange(SIZE))[None, :]
    net = Contest(n, x.shape[-1], key)
    opt = torch.optim.AdamW(net.parameters(), lr=0.004, weight_decay=0.08, fused=True)

    def encode(idx):
        return net(((x[idx] - mu) * scale).clamp(-5, 5), active[idx])

    for idx in draws.unbind(1):
        opt.zero_grad(set_to_none=True)
        k = encode(idx)
        opening = (k[..., :4] + net.bias2).masked_fill(~active[idx][..., None], -1e4)
        op = F.pad(opening.transpose(2, 3).reshape(n, SIZE, 2, 2, 50), (0, 1))
        main = -(F.log_softmax(op, -1) * y[idx]).sum((-1, -2))
        q = k[row, local, ix[idx]].reshape(-1, 1, 48)
        pred, d = net.next(
            q, k.reshape(-1, 50, 48), ix[idx].reshape(-1, 1), t[idx].reshape(-1, 1), active[idx].reshape(-1, 50)
        )
        reply = F.cross_entropy(pred.reshape(-1, 101), second[idx].flatten(), reduction="none").view(n, SIZE)
        down = d.view(n, SIZE, 3).gather(2, which[idx].unsqueeze(-1)).squeeze(-1)
        loss = (
            reply * first[idx] + F.binary_cross_entropy_with_logits(down, fallen[idx], reduction="none") * residual[idx]
        )
        if net.pulse:
            loss = loss + 0.35 * first[idx] * F.binary_cross_entropy_with_logits(
                net.touch.reshape(n, SIZE), instant[idx], reduction="none"
            )
        if net.bonus:
            # Score which player wins the race when one of them
            # makes the second kill within 128 ticks.
            u = second[idx].clamp_max(99) // 2
            involved = (net.grade[ix[idx], u, 1:].sum(-1) > 0) & (second[idx] < 100) & (second[idx] % 2 == 0)
            raw = pred.reshape(n, SIZE, 101)

            def select(pos, raw=raw):
                return raw.gather(-1, (2 * pos)[..., None]).squeeze(-1)

            loss = loss + 0.5 * involved * F.softplus(select(net.rev[u]) - select(u))
        if key != "detached":
            loss = loss + 0.7 * main[:, :, 0] + 0.35 * main[:, :, 1]
        loss = (loss * importance[row, idx]).mean(1).sum()
        loss.backward()
        opt.step()
    net.eval()
    with torch.no_grad():
        m = te.sum(1).max()
        held = tensor(np.stack([np.resize(np.flatnonzero(b), m) for b in te]))
        loc = tensor(np.arange(m))[None, :] < tensor(te.sum(1))[:, None]
        back = tensor(np.argsort(np.where(te)[1]))
        hidden = torch.cat([encode(idx) for idx in held.split(96, 1)], 1)[loc][back]
        assert hidden.isfinite().all()
    return net, hidden


@torch.no_grad()
def forecast(net, x, live, p):
    # Score every first candidate. Keep an integrated second-pair matrix
    # and the conditional seven-state branch law for all 100 queries.
    n = len(x)
    i = tensor(np.arange(100) % 50)[None].expand(n, -1)
    t = tensor(np.arange(100) // 50)[None].expand(n, -1)
    logits, down = net.next(x.repeat(1, 2, 1), x, i, t, live)
    probs = logits.softmax(-1)
    q = probs[..., :100].view(n, 100, 50, 2)
    more = q.sum(-1)
    own, same, dies = net.grade[i].unbind(-1)
    stop = probs[..., 100]
    again = (more * own).sum(2)
    reverse = (more * (1 - own - dies)).sum(2)
    early, late = (q * dies[..., None]).sum(2).unbind(-1)
    mass = torch.stack([stop, again, reverse], -1)
    lost = mass * down.sigmoid()
    safe = mass - lost
    cond = torch.stack(
        [safe[:, :, 0], lost[:, :, 0], safe[:, :, 1], lost[:, :, 1], early, safe[:, :, 2], lost[:, :, 2] + late], 2
    )
    per = p.reshape(n, 100, 1)
    timed = (per * probs).sum(1)
    returns = (per * (q[..., 0] * dies)).sum(1)
    repeat = (per * (q[..., 0] * same)).sum(1)
    threat = (q[..., 0] * same).sum(2).reshape(n, 2, 50)
    return cond.view(n, 2, 50, 7), timed, returns, repeat, threat, net.touch.sigmoid().reshape(n, 2, 50), probs


def train(z, split, key):
    start = time.monotonic()
    pack0 = pack(z, "linked", split)
    train, test = pack0[:2]
    use = test.any(0)
    labels = truth(z)
    weight = tensor(scheme(z["group"], train, test, key))
    data = (pack0, labels, weight, tensor(immediate(z).astype("f")))
    p = tensor(opening(split, z["r"][use]).astype("f"))
    live = pack0[3][tensor(use)]
    actual = tensor(use)
    where = labels[0][actual] + 50 * labels[1][actual]
    outs = []
    for seed in SEEDS:
        net, x = one(data, key, seed)
        results = []
        for s in range(0, len(x), 256):
            a = slice(s, s + 256)
            cond, timed, returns, repeat, threat, touch, allprobs = forecast(net, x[a], live[a], p[a])
            diag = allprobs[torch.arange(len(cond), device=DEVICE), where[a]]
            results.append((cond, timed, returns, repeat, threat, touch, diag))
        outs.append([torch.cat(vals) for vals in zip(*results, strict=True)])
    out = {
        k: torch.stack(vals).mean(0).cpu().numpy()
        for k, vals in zip(
            ["cond", "timed", "returns", "repeat", "threat", "touch", "given"], zip(*outs, strict=True), strict=True
        )
    }
    np.testing.assert_allclose(out["cond"].sum(3), 1.0, atol=1.0e-6)
    np.testing.assert_allclose(out["timed"].sum(1), p.cpu().numpy().sum((1, 2)), atol=1.0e-6)
    np.testing.assert_allclose(out["returns"].sum(1), (out["cond"][..., 4] * p.cpu().numpy()).sum((1, 2)), atol=1.0e-6)
    assert not (out["timed"][:, :100].reshape(-1, 50, 2) * ~z["valid"][use, :, None]).any()
    assert np.isfinite(out["cond"]).all() and out["cond"].min() >= -1e-6
    np.testing.assert_allclose(out["repeat"].sum(1), (p.cpu().numpy() * out["threat"]).sum((1, 2)), atol=1e-6)
    assert (out["threat"] <= out["cond"][..., 2:4].sum(3) + 1e-6).all()
    if key in ("direct", "duel"):
        del out["touch"]
    np.savez(path(split, key), r=z["r"][use], **out)
    print(
        split,
        key,
        round(time.monotonic() - start, 2),
        "s",
        torch.cuda.max_memory_allocated() // 2**20,
        "MiB",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, b = inputs()
    z = previous(z, b, "drive")
    del b
    with np.load(GRID) as f:
        g = {k: f[k] for k in ("r", "grid", "valid", "block", "swap")}
        for k in ("r", "valid"):
            np.testing.assert_array_equal(g[k], z[k])
    for s in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if s == "strict" else ()):
            x = tokens(g, key)
            train(dict(z, base=np.concatenate([z["base"], x], 2)), s, key)
