"""Cobaltite. Time, direction and identity of a carrier group fight.

Fit a three-bin competing risk among all directed legal damage links,
then branch on personal quiet, involvement of the carrier, conversion
to kill and a trade, defender survival, movement, casualty advantage,
plant and win. Integrate over unobserved links at inference. Also
forecast plant and round odds in the no-link branch. On identical
inputs compare direct CT heads alone and with joint training. Direct
and sequence models mask the same spectator links.

Primary first read with a companion, six-way CT Brier versus the
direct-only refit. Also test removing the new shared report features,
frozen projection, wrong listener, earlier window, history, gun,
smoke and team controls. Strict first and all retain loose clocks to
match the friendly study. Development only. Series intervals hold
model fits fixed. Stored forecasts are rounded for local replay.
"""

from hashlib import sha256

import numpy as np
import pandas as pd
from cobaltitebank16 import BINS, TASK, masks, read
from gapfresh16 import rotate
from lazulitenet16 import SEEDS, F, Net, add, fit, load, tensor, time, torch
from lazulitescore16 import OUT, SPLIT, brier, record, setup
from perovskitefire16 import design as prior
from petaliteear16 import history

MAIN = ("relay", "direct", "still")
TEST = ("alone", "veil", "silent", "nohistory", "mute", "wrong", "stale", "noeye", "inactive", "flat", "plain")
BRANCH = (2, 4, 5, 6, 7, 8, 9, 10, 11, 12)
OFF = (
    [-5.0, -5.0, -4.0]
    + [0.2, -0.6, -1.0, -0.7, -1.4, 1.0, -0.5, -1.0, 0.1, -0.6]
    + [-2.9, -3.6, -4.0, -3.5, -4.0, -4.2, -5.0, -5.6, -3.5, -4.0, -4.2, -3.6, -4.4]
    + [-1.0, 0.1, -1.0, 0.1]
    + [0.0] * 9
)


def path(study):
    return OUT / f"cobaltite{study}-review-local.npz"


def sound(z, b, k):
    if "audio" not in z:
        z["audio"] = history(z, b)
    _, nodes, eye = z["audio"]
    blocks = []
    for j, (now, old) in enumerate(nodes):
        a = old if k == "stale" else now
        if k in ("mute", "silent") or (j == 0 and k == "gun") or (j == 1 and k == "step"):
            a = a * 0
        if k == "wrong" and j == 0:
            a = a[np.arange(len(a))[:, None], rotate(b["live"])]
        blocks.append(a)
    blocks.append(eye[..., None] * (k != "noeye"))
    return np.concatenate(blocks, -1) * b["live"][..., None]


def design(z, b, o, k):
    x, e = prior(z, b, k if k in ("alone", "veil", "inactive", "still", "silent", "nohistory") else "relay")
    n = len(x)
    g = sound(z, b, k)
    m = np.pad(o["group"], ((0, 0), (0, 5)))
    a = np.concatenate([g, m[..., None], o["kit"][:, 2]], -1).reshape(n, 2, 5, -1).astype("f")
    actor = tensor(a)
    rival = actor.flip(1)[:, :, None].expand(-1, -1, 5, -1, -1)
    eligible = tensor(o["link"].reshape(n, 2, 5, 5, 1).astype("f"))
    return torch.cat([x, actor], -1), torch.cat([e[..., :-1], rival * e[..., -1:], eligible, e[..., -1:]], -1)


def target(o, friendly):
    edge = o["edge"]
    ct = o["ct"] - 5
    d = (edge >= 25).astype(int)
    ix = ct * 2 + d if friendly else (ct * 2 + d) * 5 + o["attack"]
    select = ix[:, None] == np.arange(10 if friendly else 50)
    obs = select[..., None] & o["target"][:, None, :]
    clock = np.searchsorted(BINS, o["lag"])[:, None, None] == np.arange(3)
    values = np.stack([o["plant"], o["win"]], -1)
    return np.concatenate([clock & obs[..., :1], obs, np.broadcast_to(values[:, None], (*select.shape, 2))], -1)


class Relay(Net):
    def __init__(self, n, da, de):
        super().__init__(n, da, de)
        self.offset = torch.tensor(OFF, device="cuda")

    def forward(self, x, e):
        n, b = x.shape[:2]
        q = super().forward(x, e)
        live = e[..., -1:].reshape(n, b, 50, 1) > 0
        legal = e[..., -2:-1].reshape(n, b, 50, 1) > 0
        price = (q[..., 26:30] * live).sum(2) / live.sum(2).clamp_min(1)
        a = q[..., :26].masked_fill(~legal, -1.0e4).reshape(n, b, 2, 5, 5, 26)
        # Group each CT, then outgoing T and outgoing CT, then T slot.
        aligned = torch.stack([a[:, :, 0].transpose(2, 3), a[:, :, 1]], 3)
        return aligned.reshape(n, b, 50, 26), price


def objective(out, y, _):
    q, w = out
    t = q[..., :3]
    event = y[..., :3]
    h = event.sum(2)
    if Relay.kind == "flat":
        clock = F.pad(t.flatten(-2), (0, 1)).logsumexp(-1)
    else:
        clock = (F.pad(t, (0, 0, 0, 1)).logsumexp(2) * (1 - h.cumsum(-1) + h)).sum(-1)
    race = clock - (t * event).sum((2, 3))
    labels = y[..., 3:16]
    hit, late, kill = labels[..., 0], labels[..., 1], labels[..., 5]
    risk = torch.stack([late, hit, hit, kill, kill, hit, hit, hit, hit, hit], -1)
    branch = (F.softplus(q[..., 3:13]) * risk - q[..., 3:13] * labels[..., BRANCH]).sum((2, 3))
    d = q[..., 13:].reshape(*q.shape[:2], 5, -1, 13).logsumexp(3)
    truth = labels.reshape(*q.shape[:2], 5, -1, 13).sum(3)
    raw = (F.pad(d, (0, 0, 0, 1)).logsumexp(2) - (d * truth).sum(2)).sum(-1)
    end = F.softplus(w) - y[..., 0, 16:18].repeat(1, 1, 2) * w
    loss = 0.16 * raw + 0.45 * end[..., 2:].sum(-1)
    if Relay.kind != "direct":
        loss = loss + race + 0.45 * end[..., :2].sum(-1) * (1 - h.sum(-1))
        if Relay.kind != "plain":
            loss = loss + 0.27 * branch
    return loss.mean(1).sum()


def decode(out):
    q, w = out
    n, b, s = q.shape[:3]
    t = q[..., :3]
    if Relay.kind == "flat":
        p = F.pad(t.flatten(-2), (0, 1)).softmax(-1)[..., :-1].reshape_as(t)
    else:
        h = F.pad(t, (0, 0, 0, 1)).softmax(2)
        p = h[..., :s, :] * F.pad(h[..., s:, :2].cumprod(-1), (1, 0), value=1.0)
    prob = p.sum(-1)
    late = p[..., 2]
    ct = (torch.arange(s, device="cuda") // (s // 10)) % 2
    clean, carrier, kill, drop, trade, live, ahead, plant, win, move = q[..., 3:13].sigmoid().unbind(-1)
    a = prob * kill
    seq = (
        torch.stack(
            [
                prob,
                late,
                late * clean,
                prob * ct,
                prob * carrier,
                a,
                a * drop,
                a * trade,
                prob * live,
                prob * ahead,
                prob * plant,
                prob * win,
                prob * move,
            ],
            -1,
        )
        .reshape(n, b, 5, -1, 13)
        .sum(3)
    )
    d = q[..., 13:].reshape(n, b, 5, -1, 13).logsumexp(3)
    raw = F.pad(d, (0, 0, 0, 1)).softmax(2)[..., :5, :]
    price = w.sigmoid()
    total = seq[..., 10:12].sum(2) + price[..., :2] * (1 - prob.sum(2, keepdim=True)).clamp_min(0)
    return torch.cat([seq, raw, torch.cat([total, price[..., 2:]], -1)[:, :, None].expand(-1, -1, 5, -1)], -1)


def truth(o):
    return (o["ct"][:, None] == np.arange(5, 10))[..., None] & o["target"][:, None, :]


def metrics(o, q, direct=False, plain=False):
    p = q[..., 13:26] if direct else q[..., :13]
    assert not (p * ~o["live"][:, 5:, None]).any()
    assert p.sum(1).max() < 1.0001
    if not direct:
        assert (p[..., 1:] <= p[..., :1] + 1.0e-6).all()
        assert (p[..., 6:8] <= p[..., 5:6] + 1.0e-6).all()
        assert (p[..., 2] <= p[..., 1] + 1.0e-6).all()
    d = p - truth(o)
    err = {k: brier(d[..., i]) for i, k in enumerate(TASK) if not plain or i < 2 or i == 3}
    err["any"] = d[..., 0].sum(1) ** 2
    if not plain:
        err.update(
            plant15=(q[:, 0, 28 if direct else 26] - o["plant"]) ** 2,
            round=(q[:, 0, 29 if direct else 27] - o["win"]) ** 2,
        )
    return err


def run(study, model, make, main, test, *, name=None):
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    _, b, u, fr, _ = setup()
    z = add(load())
    o = read()
    np.testing.assert_array_equal(u, o["u"])
    y = tensor(target(o, study == "ear").astype("f"))
    bank = {s: {} for s in SPLIT}
    digest = sha256()
    save = {}
    rows = []
    anchors = {}
    for k in main + test:
        Relay.kind = k
        args = (*make(z, b, o, k), y)
        for s in SPLIT if k in main else ("strict",):
            start = time.monotonic()
            split = z[s][..., u]
            assert (split[1].sum(0) == 1).all() and not (split[0] & split[1]).any()
            pred = torch.stack([fit(args, split, "short", seed, model, objective, decode) for seed in SEEDS]).mean(0)
            q = pred.cpu().numpy().astype(float)
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() < 1.00001
            digest.update(f"{s}/{k}".encode())
            digest.update(q.tobytes())
            bank[s][k] = metrics(o, q, k == "direct", k == "plain")
            if k == main[0]:
                anchors[s] = q
                bank[s]["head"] = metrics(o, q, True)
                swap = rotate(o["live"])[:, 5:] % 5
                v = q[np.arange(len(q))[:, None], swap] * o["live"][:, 5:, None]
                bank[s]["wrong_slot"] = {a: brier(v[..., i] - truth(o)[..., i]) for i, a in enumerate(TASK)}
            if k == "direct":
                a = anchors[s][..., :13]
                d = q[..., 13:26]
                match = d * (a.sum(1, keepdims=True) / d.sum(1, keepdims=True).clip(1.0e-30))
                bank[s]["matched"] = {key: brier(match[..., i] - truth(o)[..., i]) for i, key in enumerate(TASK)}
            if s == "strict" and k in main:
                save[k] = np.rint(q[..., :26] * 65535).astype("u2")
                save[k + "_value"] = np.rint(q[:, 0, 26:] * 65535).astype("u2")
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)
    for s, tests in bank.items():
        primary = tests.pop(main[0])
        record(rows, s, fr, masks(o), primary, tests)
    df = pd.DataFrame(rows)
    name = name or f"cobaltite{study}"
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
    np.savez_compressed(OUT / f"{name}-review-local.npz", u=u, digest=digest.hexdigest(), **save)
    print(digest.hexdigest())
    print(df.query("scope=='escort' and task=='contest' and ref=='direct'").to_string(index=False))


if __name__ == "__main__":
    run("fire", Relay, design, MAIN, TEST)
