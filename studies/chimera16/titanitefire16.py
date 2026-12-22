"""Titanite. A race for C4 with movement and trade supervision.

Fit competing hazards for three pickup windows among live T slots.
Predict survival, plant, net advantage and T round win jointly with
pickup identity, integrating over time. Price a no-recovery round
using a separate win head. Predict every active player's approach,
proximity, death and first kill / revenge / victim as auxiliary tasks.
Use no realized branches when forecasting. Auxiliary labels cover
both sides on spectator runs and only the T side on friendly runs.

Primary strict first loose read, six-class named recovery versus
direct-only heads. Refit by development split and use fixed-fit paired
series intervals. Static removes only marker velocity terms. Shuffle
rotates release features among live allies. Reverse flips projection.
"""

from hashlib import sha256

import numpy as np
import pandas as pd
from cedarview16 import first
from gapfresh16 import rotate
from lazulitenet16 import SEEDS, F, Net, add, fit, load, tensor, time, torch
from lazulitescore16 import OUT, SPLIT, brier, record, setup
from perovskitefire16 import design as prior
from titanitebank16 import TASK, geom, read

MAIN = ("race", "direct", "static")
TEST = (
    "blank",
    "mirror",
    "shuffle",
    "stale",
    "reverse",
    "still",
    "veil",
    "silent",
    "nohistory",
    "alone",
    "solo",
    "plain",
)
OFF = (
    [-4.0, -3.6, -3.4]
    + [1.9] * 3
    + [0.1] * 3
    + [-0.7] * 3
    + [-0.1] * 3
    + [-2.9, -3.2, -3.0, -3.4, -4.2, -3.6]
    + [-0.9, -2.0, -1.6, -2.2, -4.1, -2.2, -0.2, -0.2]
    + [0.0] * 10
)


def path(study):
    return OUT / f"titanite{study}-review-local.npz"


def masks(o):
    r = o["r"]
    one = np.zeros(len(r), bool)
    one[first(r, o["t"], -np.arange(len(r)))] = True
    assert one.sum() == 903
    return dict(
        all=np.ones(len(r), bool),
        first=one,
        death=o["died"],
        placed=~o["died"],
        choice=one & (o["live"][:, :5].sum(1) > 1),
    )


def design(z, b, o, k):
    x, e = prior(z, b, k if k in ("still", "veil", "silent", "nohistory", "alone") else "race")
    ix = tensor(o["h"])
    x, e = x[ix], e[ix]
    a = tensor(geom(o, k))
    rival = a.flip(1)[:, :, None].expand(-1, -1, 5, -1, -1)
    if k == "solo":
        x = x * 0
        e = torch.cat([e[..., :-1] * 0, e[..., -1:]], -1)
        rival = rival * 0
    return torch.cat([x, a], -1), torch.cat([e[..., :-1], rival, e[..., -1:]], -1)


def target(o):
    when = np.searchsorted([63, 159, 320], o["wait"])[:, None, None] == np.arange(3)
    y = o["y"]
    p = np.concatenate([when & y[..., j, None] for j in (0, 2, 3, 4, 5)] + [y], -1)
    return np.concatenate(
        [
            np.pad(p, ((0, 0), (0, 5), (0, 0))),
            o["aux"],
            o["live"][..., None],
            np.broadcast_to(o["win"][:, None, None], o["live"].shape + (1,)),
        ],
        -1,
    )


class Race(Net):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor(OFF, device="cuda")

    def forward(self, x, e):
        n, b = x.shape[:2]
        q = super().forward(x, e).reshape(n, b, 10, 5, 39)
        return q.logsumexp(3) - e[..., -1].reshape(n, b, 10, 5).sum(3, keepdim=True).clamp_min(1).log()


def win_logits(q):
    a = q[..., :5, 27:29]
    live = (a[..., :1] > -100).float()
    return (a * live).sum(2) / live.sum(2).clamp_min(1.0)


def objective(q, y, _):
    t = q[..., :5, :3]
    event = y[..., :5, :3]
    h = event.sum(2)
    race = (F.pad(t, (0, 0, 0, 1)).logsumexp(2) * (1 - h.cumsum(-1) + h)).sum(-1) - (event * t).sum((2, 3))
    v = q[..., :5, 3:15]
    branch = (F.softplus(v) * event.repeat(1, 1, 1, 4) - v * y[..., :5, 3:15]).sum((2, 3))
    d = q[..., :5, 15:21]
    direct = (F.pad(d, (0, 0, 0, 1)).logsumexp(2) - (d * y[..., :5, 15:21]).sum(2)).sum(-1)
    w = win_logits(q)
    missed, base = (F.softplus(w) - y[..., 0, 28:29] * w).unbind(-1)
    j = q.shape[2]
    a = q[..., 21:27]
    aux = (F.softplus(a) * y[..., :j, 27:28] - a * y[..., :j, 21:27]).sum((2, 3))
    loss = 0.27 * direct + 0.45 * base
    if Race.kind != "direct":
        loss = loss + race + 0.55 * branch + 0.55 * missed * (1 - h.sum(-1))
        if Race.kind != "plain":
            loss = loss + 0.095 * aux
    return loss.mean(1).sum()


def decode(q):
    t = q[..., :5, :3]
    p = F.pad(t, (0, 0, 0, 1)).softmax(2)
    hit = p[..., :5, :] * F.pad(p[..., 5:, :2].cumprod(-1), (1, 0), value=1.0)
    items = [hit.sum(-1), hit[..., 1:].sum(-1)] + [(hit * x).sum(-1) for x in q[..., :5, 3:15].sigmoid().split(3, -1)]
    seq = torch.stack(items, -1)
    direct = F.pad(q[..., :5, 15:21], (0, 0, 0, 1)).softmax(2)[..., :5, :]
    nop, raw = win_logits(q).sigmoid().unbind(-1)
    price = nop * p[..., 5, :].prod(-1) + seq[..., 5].sum(2)
    return torch.cat([seq, direct, torch.stack([price, raw], -1).unsqueeze(2).expand(-1, -1, 5, -1)], -1)


def metrics(o, q, direct=False):
    p = q[..., 6:12] if direct else q[..., :6]
    assert not (p * ~o["live"][:, :5, None]).any()
    assert p.sum(1).max() < 1.0001
    if not direct:
        assert (p[..., 1:] <= p[..., :1] + 1.0e-6).all()
    d = p - o["y"]
    return {k: brier(d[..., i]) for i, k in enumerate(TASK)} | dict(
        any=d[..., 0].sum(1) ** 2, round=(q[:, 0, 13 if direct else 12] - o["win"]) ** 2
    )


def run(study, model, make, main, test):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    _, b, u, fr, _ = setup()
    z = add(load())
    o = read()
    np.testing.assert_array_equal(u[o["h"]], o["u"])
    y = tensor(target(o).astype("f"))
    bank = {s: {} for s in SPLIT}
    digest = sha256()
    save = {}
    rows = []
    for k in main + test:
        Race.kind = k
        args = (*make(z, b, o, k), y)
        for s in SPLIT if k in main else ("strict",):
            start = time.monotonic()
            split = z[s][..., o["u"]]
            assert (split[1].sum(0) == 1).all() and not (split[0] & split[1]).any()
            pred = torch.stack([fit(args, split, "short", seed, model, objective, decode) for seed in SEEDS]).mean(0)
            q = pred.cpu().numpy().astype(float)
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() < 1.00001
            digest.update(f"{s}/{k}".encode())
            digest.update(q.tobytes())
            bank[s][k] = metrics(o, q, k == "direct")
            if k == main[0]:
                bank[s]["head"] = metrics(o, q, True)
                swap = rotate(o["live"])[:, :5] % 5
                v = q[np.arange(len(q))[:, None], swap] * o["live"][:, :5, None]
                bank[s]["wrong_slot"] = {a: brier(v[..., i] - o["y"][..., i]) for i, a in enumerate(TASK)}
            if k in main:
                save[s + "_" + k] = np.rint(q * 65535).astype("u2")
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)
    for s, tests in bank.items():
        primary = tests.pop(main[0])
        record(rows, s, fr.iloc[o["h"]], masks(o), primary, tests)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"titanite{study}.csv", index=False, float_format="%.10f")
    np.savez_compressed(path(study), u=o["u"], digest=digest.hexdigest(), **save)
    print(digest.hexdigest())
    print(df.query("scope=='first' and task=='who' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    run("fire", Race, design, MAIN, TEST)
