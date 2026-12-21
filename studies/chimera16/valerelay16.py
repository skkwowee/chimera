"""Who can trade a hypothetical opener from the same firing lane?

Augment the Vale Drive conditional distribution with a specific link
between I opening against J and a remaining opponent K. At each possible
I displacement with an unsmoked opening against J, can K cover that
spot? Seven signals include a static ray, smoke screen, readiness,
alignment, wide separation, their interaction and recent approach.
K can kill I, or I can kill K. Learn separate logit shifts for these
two orders and the two response times, with zero initial coefficients.
All other legal pairs compete as before. The victim J is removed.

Member adds only those local terms. Pool appends 16 aggregate features
for both directions to each encoder input. Both does both. Zero has
the larger input width with 32 zero channels. Rotate moves a specific
guard's features to the next surviving guard, excluding J. Wrong and
lag change guard readiness or heading in the aggregate only. Static
and smoke use only the first or second guard ray. Trade restricts the
local effect to returning fire, repeat to a second kill by the opener.

Same development masks, optimizer and loss as Larch. Held predictions
integrate over every legal opening. Factual openings enter only training
labels and the separately stored diagnostic. No reserve use.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import argparse
from functools import partial

import numpy as np
import torch
from estuarynet16 import DEVICE, tensor
from history16 import OUT
from islegrid16 import I, J
from larchnet16 import DIES, SAME, SIZE, STEPS, Relay
from shoalgrid16 import REV
from torch.nn import functional as F
from valenet16 import SPLITS, design, inputs, train

MAIN = ("member", "pool", "both")
TEST = ("zero", "rotate", "wrong", "lag", "static", "smoke", "trade", "repeat")


def path(s, key):
    return OUT / f"valerelay-{s}-{key}-local.npz"


class Crossfire(Relay):
    def __init__(self, n, width, key, members):
        super().__init__(n, width, key)
        self.members = members
        self.delta = torch.nn.Parameter(torch.zeros(n, 7, 4, device=DEVICE))
        responded = (DIES[:, :, None] * np.eye(5)[I % 5]) * (key != "repeat")
        continued = (SAME[:, :, None] * np.eye(5)[J % 5]) * (key != "trade")
        self.register_buffer("pair", tensor(np.concatenate([responded, continued], 2).astype("f")))

    def next(self, q, k, i, t, live):
        logits, down = super().next(q[..., :48], k[..., :48], i, t, live)
        if self.members is None:
            return logits, down
        n, m = i.shape
        row = q[:, :, 48].long()
        fold = q[:, 0, 49].long()
        h = self.members[row, i]
        if self.training:
            # The sampler generates one block of SIZE queries per fold.
            effect = torch.bmm(h.reshape(-1, SIZE * 5, 7), self.delta)
        else:
            effect = torch.bmm(h.reshape(n, m * 5, 7), self.delta[fold])
        v = effect.reshape(n * m, 5, 2, 2).transpose(1, 2).reshape(n * m, 10, 2)
        shift = torch.bmm(self.pair[i].reshape(n * m, 50, 10), v)
        return logits + F.pad(shift.reshape(n, m, 100) * 3.0, (0, 1)), down


def learn(data, key, seed, member):
    (tr, te, x, active, mu, scale, y, _), labels, importance = data
    ix, t, second, first, residual, which, fallen = labels
    torch.manual_seed(seed)
    n = len(tr)
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(a), (STEPS, SIZE)) for a in tr]))
    row = tensor(np.arange(n))[:, None]
    local = tensor(np.arange(SIZE))[None, :]
    net = Crossfire(n, x.shape[-1], key, member)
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
        # Metadata selects only the historical ray bank and corresponding
        # fold weights. It never enters a learned activation.
        meta = torch.stack([idx, row.expand_as(idx)], 2).reshape(-1, 1, 2)
        q = torch.cat([q, meta.float()], 2)
        pred, d = net.next(
            q, k.reshape(-1, 50, 48), ix[idx].reshape(-1, 1), t[idx].reshape(-1, 1), active[idx].reshape(-1, 50)
        )
        reply = F.cross_entropy(pred.reshape(-1, 101), second[idx].flatten(), reduction="none").view(n, SIZE)
        down = d.view(n, SIZE, 3).gather(2, which[idx].unsqueeze(-1)).squeeze(-1)
        loss = (
            reply * first[idx] + F.binary_cross_entropy_with_logits(down, fallen[idx], reduction="none") * residual[idx]
        )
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
        demo, which_fold = np.where(te)[1], np.where(te)[0]
        meta = tensor(np.stack([demo, which_fold], 1))[back]
        assert torch.equal(meta[:, 0], tensor(np.flatnonzero(te.any(0))))
        hidden = torch.cat([hidden, meta[:, None, :].expand(-1, 50, 2).float()], 2)
    return net, hidden


def data():
    z, b = inputs()
    for name, keys in [("valeline", ("probe", "wrong", "lag")), ("valeline-member", ("member",))]:
        with np.load(OUT / f"{name}-local.npz") as f:
            for k in ("valid", "r"):
                np.testing.assert_array_equal(f[k], z[k])
            for k in keys:
                b["cross_" + k] = f[k].astype("f")
    e = b["cross_member"]
    n = len(e)
    live = z["valid"].reshape(n, 10, 5).any(2)
    slots = np.arange(5)
    ok = live[:, 5 * (J // 5)[:, None] + slots] & (slots != J[:, None] % 5) & z["valid"][:, :, None]
    assert e.shape == (n, 50, 5, 7) and not e[~ok].any()
    np.testing.assert_allclose(e[:, :, :, 1:].max(2), b["cross_probe"][:, :, [0, 1, 2, 3, 4, 7]], atol=1e-6)
    peer = np.broadcast_to(slots, ok.shape)
    for k in range(4, 0, -1):
        other = (slots + k) % 5
        peer = np.where(ok & ok[:, :, other], other, peer)
    b["cross_rotate"] = np.take_along_axis(e, peer[:, :, :, None], axis=2)
    np.testing.assert_allclose(e.astype(float).sum(2), b["cross_rotate"].astype(float).sum(2))
    return z, b


def features(z, b, key):
    v = design(z, b, "drive")
    if key in ("pool", "both", "zero", "lag", "wrong"):
        a = b["cross_" + (key if key in ("lag", "wrong") else "probe")]
        if key == "zero":
            a = np.zeros_like(a)
        v["base"] = np.concatenate([v["base"], a, a[:, REV]], 2)
    if key in ("pool", "zero", "lag", "wrong"):
        return v, None
    h = b["cross_rotate" if key == "rotate" else "cross_member"]
    if key in ("static", "smoke"):
        h = h * np.eye(7, dtype="f")[int(key == "smoke")]
    return v, tensor(h)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--model", choices=MAIN + TEST)
    args = parser.parse_args()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
    z, b = data()
    for split in [args.split] if args.split else SPLITS:
        for key in [args.model] if args.model else MAIN + (TEST if split == "strict" else ()):
            v, h = features(z, b, key)
            train(v, split, key, output=path, learn=partial(learn, member=h))
