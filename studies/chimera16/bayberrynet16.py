"""Bayberry. Is the next fighter also the C4 collector?

At the Salal injury clock forecast a release, a collector and the
first positive opposing gun damage after release. The latter can run
up to half a second after pickup or until five seconds from impact,
whichever comes first. When nobody picks up use all five seconds.
Ignore tied first hits from different directed pairs. Drop in hand
must be fatal and in the next two seconds, following Aster. On ground
the release clock is the impact. The fighting player on T can be the
collector or anyone else living at the pause. This identifies concurrency
with recovery, not intent or covering fire. All events use demo ticks.

Primary is strict development Brier on 3019 ground clocks for collector,
T, CT and hit direction, including null outcomes. Coupled marginalizes
over all eleven possible collection and timing states before scoring.
Parallel uses an independent exchange head conditional on a release.
Information through the injury tick alone enters the features.
"""

import os

os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import time

import numpy as np
import torch
from asterpace16 import features as race
from asterpick16 import DEVICE, OUT, SEEDS, SPLITS, data, development, labels, splits, tensor
from asterpick16 import features as personal
from gapfresh16 import rotate
from sumacnet16 import standard
from torch import nn
from torch.nn import functional as F
from ulmusbank16 import REV
from xyliabank16 import BANK as ROUTE

MAIN = ("coupled", "parallel", "solo")
TEST = ("simple", "noroute", "still", "peer", "old", "wrong", "team", "nosound", "local")


def path(s, key):
    return OUT / f"bayberrynet-{s}-{key}-local.npz"


def outcomes(t, b):
    with np.load(OUT / "popfire-local.npz") as f:
        ev = f["events"]
    ev = ev[(ev[:, 2] >= 0) & (ev[:, 3] >= 0) & (ev[:, 2] // 5 != ev[:, 3] // 5) & (ev[:, 4] > 0)]
    lo, hi = np.searchsorted(ev[:, 0], [t["r"], t["r"] + 1])
    n = len(lo)
    lag = np.full((n, 3), 999, np.int64)
    fight = np.full_like(lag, 50)
    for j, (a, z) in enumerate(zip(lo, hi, strict=True)):
        _, tick, k, v, _, kind, hp = ev[a:z].T
        dt = tick - t["clock"][j]
        edge = 10 * np.minimum(k, v) + 2 * (np.maximum(k, v) - 5) + (k >= 5)
        cut = min(b["acquire"][j] + 32, 320)
        gun = (kind == 0) & (hp > 0)
        for i, (u, h, mask) in enumerate(
            [(0, 320, gun), (b["release"][j], cut, gun), (b["release"][j], cut, kind == 1)]
        ):
            ok = (dt > u) & (dt <= h) & mask
            if ok.any():
                first = dt[ok].min()
                pos = edge[ok & (dt == first)]
                if (pos == pos[0]).all():
                    lag[j, i] = first
                    fight[j, i] = pos[0]
    mark, y = labels(t, b)
    valid = fight[:, 1] < 50
    ix = np.arange(n)[valid]
    raw = t["live"][np.arange(n)[:, None], t["order"]]
    assert raw[ix, fight[valid, 1] // 10].all() and raw[ix, 5 + fight[valid, 1] // 2 % 5].all()
    assert not (b["held"] & valid & (fight[:, 1] // 10 == b["holder"])).any()
    state = np.minimum(mark // 2, 10)
    return dict(y=np.c_[y, state, fight], fight=fight, lag=lag, state=state)


def features(t, b, route, key):
    if key in ("still", "old", "team", "wrong", "nosound", "peer"):
        x, z, live, hand = personal(t, b, key)
        pre = race(t, b, "stop")[0]
        x = torch.cat([x, pre[..., x.shape[-1] :]], -1)
    else:
        x, z, live, hand = race(t, b, "stop")
    row = np.arange(len(t["r"]))[:, None]
    order = t["order"]
    # Each pair is indexed by real T and CT slot within the demo.
    ts = order[:, :5].repeat(5, axis=1)
    cs = np.tile(order[:, 5:], (1, 5))
    edge = 5 * ts + cs % 5
    geo = t["geom"]
    parts = []
    for a, c, k in [(ts, cs, edge), (cs, ts, REV[edge])]:
        cur = geo[row, 3, a, c]
        old = geo[row, 1, a, c]
        nav = route[row, k].copy()
        if key == "solo":
            nav[..., 6:] = 0
        if key == "noroute":
            nav.fill(0)
        if key == "peer":
            other = rotate(t["live"])[row, c]
            nav = route[row, 5 * a + other % 5]
        if key == "simple":
            cur, old, nav = cur * 0, old * 0, nav * 0
        parts.extend([cur, cur - old, nav.reshape(len(row), 25, -1)])
    return x, z, live, hand, tensor(np.concatenate(parts, -1).astype("f"))


class Team(nn.Module):
    def __init__(self, n, a, c, e, key):
        super().__init__()
        self.key = key

        def w(i, j, g=1.0):
            return nn.Parameter(torch.randn(n, i, j, device=DEVICE) * (g / i**0.5))

        self.unit = w(a, 24)
        self.bias = nn.Parameter(torch.zeros(n, 1, 24, device=DEVICE))
        self.edge = w(e, 24)
        self.src = w(24, 24, 0.7)
        self.dst = w(24, 24, 0.7)
        self.msg = w(24, 24, 0.6)
        self.cast = w(48 + c, 24, 0.7)
        self.actor = w(24, 24, 0.8)
        self.head = w(24, 5, 0.35)
        self.threat = w(24, 8, 0.30)
        self.adjust = nn.Parameter(torch.zeros(n, 1, 3, 2, device=DEVICE))
        self.match = tensor(np.arange(11)[:, None] // 2 == np.arange(25) // 5)
        self.kind = tensor(np.r_[np.arange(10) % 2, 2])

    def forward(self, x, z, live, hand, e):
        n, m = live.shape[:2]
        a = F.dropout(F.silu(x.flatten(1, 2) @ self.unit + self.bias), 0.12, self.training)
        h = (e.flatten(1, 2) @ self.edge).reshape(n, m, 5, 5, 24)
        h = h + (a @ self.src).view(n, m, 10, 24)[:, :, :5, None] + (a @ self.dst).view(n, m, 10, 24)[:, :, None, 5:]
        legal = live[:, :, :5, None] & live[:, :, None, 5:]
        h = F.dropout(F.silu(h), 0.10, self.training).masked_fill(~legal[..., None], -1.0e3)
        g = torch.cat([h.amax(3), h.amax(2)], 2) * live[..., None]
        if self.key == "local":
            g = g * 0
        status = a.view(n, m, 10, 24).masked_fill(~live[..., None], -1.0e3)
        cast = torch.cat([status.view(n, m, 2, 5, 24).amax(3).flatten(-2), z], -1) @ self.cast
        p = F.silu(
            a @ self.actor + g.flatten(1, 2) @ self.msg + cast[:, :, None, :].expand(n, m, 10, 24).reshape(n, -1, 24)
        )
        q = (p @ self.head).view(n, m, 10, 5)
        gate = (q[..., 0] * hand).sum(-1) - 1.9
        avail = live[:, :, :5] & ~hand[:, :, :5]
        choice = q[:, :, :5, 1:3].masked_fill(~avail[..., None], -1.0e4)
        pick = F.pad(choice.flatten(-2) - 3.35, (0, 1)).log_softmax(-1)
        unit = (h.flatten(1, 3) @ self.threat).view(n, m, 25, 8)
        broad = unit[..., :2].masked_fill(~legal.flatten(-2)[..., None], -1.0e4)
        allowed = (avail[..., None] & live[:, :, None, 5:]).flatten(-2)
        base = (unit[..., 2:4] + unit[..., :2]).masked_fill(~allowed[..., None], -1.0e4)
        offset = self.adjust.index_select(2, self.kind).unsqueeze(-2)
        link = self.match[..., None] * unit[..., None, :, 4:6]
        if self.key == "parallel":
            offset, link = offset * 0, link * 0
        reply = base.unsqueeze(-3) + offset * 6 + link

        def law(r):
            return F.pad(r.flatten(-2) - 3.1, (0, 1)).log_softmax(-1)

        return pick, gate, q[..., 3] - 2.2, law(broad), law(reply), law(base + 0.7 * unit[..., 6:])

    def loss(self, out, y, live):
        pick, gate, death, base, reply, finish = out
        mark, allhit, hit, kill = y[..., 14:].unbind(-1)

        def ce(a, k):
            return -a.gather(-1, k[..., None]).squeeze(-1)

        combat = ce(reply.flatten(-2), 51 * mark + hit)
        free = ce(pick, mark) + 0.65 * combat + 0.25 * ce(finish, kill)
        fate = F.binary_cross_entropy_with_logits(gate, y[..., 1].float(), reduction="none") * y[..., 2]
        risk = F.binary_cross_entropy_with_logits(death, y[..., 4:14].float(), reduction="none")
        return (free * y[..., 1] + 0.5 * fate + 0.09 * (live * risk).sum(2) + 0.42 * ce(base, allhit)).mean(1).sum()

    def predict(self, out, held):
        pick, gate, _, _, reply, finish = out
        u = torch.where(held, gate.sigmoid(), 1.0)
        joint = pick.exp().unsqueeze(-1) * reply.exp() * u[..., None, None]
        take = joint[..., :10, :].view(*u.shape, 5, 2, 51)
        p = torch.cat([take.sum(-2), joint[..., 10:, :]], -2)
        p[..., -1, -1] += 1 - u
        end = u[..., None] * finish.exp()[..., :50]
        return torch.cat([p.flatten(-2), take[..., 1, :].sum(-1), end, u[..., None]], -1)


def fit(args, y, split, key, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, z, live, hand, e = args
    tr, te = split
    n = len(tr)
    model = Team(n, x.shape[-1], z.shape[-1], e.shape[-1], key)
    w = tensor(tr.astype("f"))
    mu, inv = standard(x.flatten(0, 1), (w[..., None] * live).flatten(1))
    a, b = standard(z, w)
    legal = (live[:, :5, None] & live[:, None, 5:]).flatten(1)
    em, es = standard(e.flatten(0, 1), (w[..., None] * legal).flatten(1))

    def run(k):
        return model(
            ((x[k] - mu[:, :, None]) * inv[:, :, None]).clamp(-5, 5),
            ((z[k] - a) * b).clamp(-5, 5),
            live[k],
            hand[k],
            ((e[k] - em[:, :, None]) * es[:, :, None]).clamp(-5, 5),
        )

    opt = torch.optim.AdamW(model.parameters(), lr=0.005, weight_decay=0.23, fused=True)
    draw = tensor(np.stack([rng.choice(np.flatnonzero(v), (142, 56)) for v in tr]))
    for k in draw.unbind(1):
        opt.zero_grad(set_to_none=True)
        model.loss(run(k), y[k], live[k]).backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        size = te.sum(1).max()
        ix = tensor(np.stack([np.resize(np.flatnonzero(v), size) for v in te]))
        keep = tensor(np.arange(size)[None] < te.sum(1)[:, None])
        p = torch.cat([model.predict(run(k), hand[k].any(-1)) for k in ix.split(64, 1)], 1)
        return p[keep][tensor(np.argsort(np.where(te)[1]))]


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    t, b = data()
    v = outcomes(t, b)
    y = tensor(v["y"])
    with np.load(ROUTE) as f:
        np.testing.assert_array_equal(f["e"], t["e"])
        route = f["routes"]
    print("hits", np.bincount((v["fight"][:, 1] < 50).astype(int)), flush=True)
    d = development()[0]
    for s in (*SPLITS, "clean"):
        tr, te = splits(d, t, s)
        tr = tr & b["active"]
        for key in MAIN + (TEST if s == "strict" else ()):
            now = time.monotonic()
            args = features(t, b, route, key)
            p = torch.stack([fit(args, y, (tr, te), key, seed) for seed in SEEDS]).mean(0).cpu().numpy()
            assert np.isfinite(p).all() and p.min() > -2.0e-6 and p.max() <= 1.000002
            np.testing.assert_allclose(p[:, :306].sum(1), 1, atol=2.0e-6)
            invalid = (~args[2] | args[3])[:, :5].cpu().numpy()
            assert not p[:, :255].reshape(-1, 5, 51)[invalid].any()
            assert (
                not p[:, :306]
                .reshape(-1, 6, 51)[:, :, :50]
                .reshape(-1, 6, 5, 5, 2)
                .transpose(0, 2, 1, 3, 4)[invalid]
                .any()
            )
            np.savez(path(s, key), e=t["e"], r=t["r"], pred=p)
            print(s, key, round(time.monotonic() - now, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
