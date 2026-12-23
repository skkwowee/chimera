"""Crocoite. Two clocks for a live player facing a specific rival.
Select a helper by its line to the rival at a missed shot. Forecast
the first rival-to-player and helper-to-rival gun injury bins. Use
both earlier and later hits, without requiring contact to continue.
Condition on two teammate deaths only during fitting. Integrate
over held Pyromorphite forecasts of joint survival to two seconds.
"""

import time

import numpy as np
from adamitenet16 import k
from carminitenet16 import ROOT, F, Net, development, g, prepare, rotate, tensor, torch
from johannsenitenet16 import forward
from pyromorphitenet16 import FILE as LAW
from pyromorphitenet16 import SETS

FILE = ROOT / "crocoitenet-pair-local.npz"
BATCH = 96
STEPS = 420


def pairs(inputs, z):
    a = inputs["stride"].cpu().numpy().reshape(-1, 5, 5, 58)
    b = a.transpose(0, 2, 1, 3)
    other = np.concatenate(
        [
            b[:, :, :, 14:28],
            b[:, :, :, :14],
            b[:, :, :, 35:42],
            b[:, :, :, 28:35],
            b[:, :, :, 42:54],
            b[:, :, :, 56:58],
            b[:, :, :, 54:56],
        ],
        3,
    )
    v = np.concatenate([a, other], 1)
    threat = v[:, :, :, 41] * (1 - v[:, :, :, 19]) * (0.05 + v[:, :, :, 36] + v[:, :, :, 37]) + 0.1 * v[:, :, :, 38] * (
        v[:, :, :, 38] >= np.exp(-2)
    )
    peak = np.take_along_axis(v, threat.argmax(2)[:, :, None, None], 2)[:, :, 0] * (threat.max(2) > 0)[:, :, None]
    x = np.concatenate(
        [
            v.max(2)[:, :, :14],
            peak[:, :, 14:42],
            peak[:, :, 54:],
            v[:, :, :, 28:42].max(2),
            threat.sum(2, keepdims=True),
        ],
        2,
    )
    # The other four players on the same side share opponent order.
    slot = np.arange(10)
    row = np.arange(len(v))[:, None]
    j = threat.argmax(2)
    own = v.reshape(len(v), 2, 5, 5, 58)
    help_line = own[:, :, :, :, 34] * (1 - own[:, :, :, :, 5]) * (0.05 + own[:, :, :, :, 29] + own[:, :, :, :, 30])
    support = help_line[row, slot // 5, :, j].copy()
    support[row, slot, slot % 5] = 0
    mask = (threat.max(2) > 0) & (support.max(2) > 0) & z["live"]
    ix, u = np.where(mask)
    r = j[ix, u]
    h = (u // 5) * 5 + support[ix, u].argmax(1)
    opponent = (1 - u // 5) * 5 + r
    assert z["live"][ix, h].all() and z["live"][ix, opponent].all() and (u != h).all()
    data = dict(ix=ix, player=u, helper=h, rival=opponent)
    helper = v[ix, h, r]
    alt = rotate(z["live"])[ix, h]
    assert (alt != h).all()

    def other_risk(who):
        risks = threat[ix, who].copy()
        risks[np.arange(len(ix)), r] = 0
        best = risks.argmax(1)
        q = v[ix, who, best]
        return np.c_[
            risks.max(1),
            risks.sum(1),
            q[:, [21, 23, 27, 28, 29, 34, 36, 37, 38, 41, 56, 57]] * (risks.max(1) > 0)[:, None],
        ]

    def make(name):
        w = alt if name == "wrong" else h
        cover = (v[ix, w, r] if name == "wrong" else helper).copy()
        extra = other_risk(w)
        if name in ("base", "line"):
            extra *= 0
        if name == "base":
            cover *= 0
        if name == "still":
            cover[:, 54:] = 0
        if name == "quiet":
            cover[:, [9, 10, 11, 12, 13, 31, 38]] = 0
        return tensor(np.c_[x[ix, u], cover[:, :14], cover[:, 28:42], cover[:, 54:], extra].astype("f"))

    return data, make


def labels(z, data):
    ix, u, h, o = [data[k] for k in ("ix", "player", "helper", "rival")]
    c = k.events()

    def lag(src, dst):
        return forward(c, (100 * z["r"][ix].astype(np.int64) + 10 * src + dst) * 10**7 + z["t"][ix], "pair")

    a, b = lag(o, u), lag(h, o)

    def bucket(t):
        return (t <= 64).astype(int) + (t > 16) * (t <= 64)

    y = 3 * bucket(a) + bucket(b)
    dead = (z["die"] <= 128) & z["live"]
    state = 2 * dead[ix, u] + dead[ix, h]
    return y, state, a, b


def law(f, split, data):
    ix, u, h = [data[k] for k in ("ix", "player", "helper")]
    v = f[split][:, :64].reshape(-1, 2, 32)[ix, u // 5]
    state = 2 * SETS[:, u % 5].T + SETS[:, h % 5].T
    p = np.stack([(v * (state == j)).sum(1) for j in range(4)], 1)
    np.testing.assert_allclose(p.sum(1), 1, atol=2e-6)
    return p


class Joint(Net):
    def __init__(self, n, d):
        super().__init__(n, d)
        self.head = torch.nn.Parameter(torch.randn(n, 16, 40, device="cuda") * 0.325)

    def forward(self, x):
        h = super().forward(x).reshape(*x.shape[:2], 5, 8)
        return F.pad(h, (1, 0))


def fit(x, y, live, tr, te, seed):
    torch.manual_seed(seed)
    net = Joint(len(tr), x.shape[-1])
    opt = torch.optim.AdamW(net.parameters(), lr=0.007, weight_decay=0.25, fused=True)
    avg = [torch.zeros_like(v) for v in net.parameters()]
    rng = np.random.default_rng(seed)
    draws = tensor(np.stack([rng.choice(np.flatnonzero(h), (STEPS, BATCH)) for h in tr]))
    for step, ix in enumerate(draws.unbind(1)):
        opt.zero_grad(set_to_none=True)
        v = net(x[ix]).log_softmax(-1)
        loss = -(v * y[ix]).sum()
        (loss / BATCH).backward()
        opt.step()
        if step >= STEPS // 2:
            with torch.no_grad():
                for a, b in zip(avg, net.parameters(), strict=True):
                    a.add_(b)
    net.eval()
    with torch.no_grad():
        for a, b in zip(avg, net.parameters(), strict=True):
            b.copy_(a / (STEPS // 2))
        length = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(h), length) for h in te]))
        valid = tensor(np.arange(length)[None] < te.sum(1)[:, None])
        rows = []
        for j in ix.split(512, 1):
            rows.append(net(x[j]).softmax(-1))
        return torch.cat(rows, 1)[valid][tensor(np.argsort(np.where(te)[1]))].cpu().numpy()


def main():
    start = time.monotonic()
    torch.use_deterministic_algorithms(True)
    inputs, z = prepare()
    data, make = pairs(inputs, z)
    y, state, a, b = labels(z, data)
    weight = np.c_[np.ones(len(y)), np.eye(4)[state]]
    target = tensor((weight[:, :, None] * np.eye(9)[y, None, :]).astype("f"))
    d = development()[0]
    save = {key: z[key] for key in ("r", "t", "u")}
    save.update(data)
    print("targets", len(y), np.bincount(y), flush=True)
    with np.load(LAW) as f:
        for key in ("r", "t", "u"):
            np.testing.assert_array_equal(f[key], z[key])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            mass = law(f, split, data)
            for name in ("base", "line", "full", "wrong", "still", "quiet"):
                if split != "strict" and name == "still":
                    continue
                x = make(name)
                ix = data["ix"]
                p = np.mean([fit(x, target, None, tr[:, ix], te[:, ix], seed) for seed in (321, 322, 323)], 0)
                q = (p[:, 1:] * mass[:, :, None]).sum(1)
                np.testing.assert_allclose(q.sum(1), 1, atol=2e-6)
                save[split + "_" + name] = q
                if name == "full":
                    save[split + "_direct"] = p[:, 0]
                    save[split + "_conditional"] = p[:, 1:]
                print(
                    split, name, round(time.monotonic() - start, 2), ((q - np.eye(9)[y]) ** 2).sum(1).mean(), flush=True
                )
    np.savez(FILE, **save)


if __name__ == "__main__":
    main()
