"""Sugilite. Given the ten players, which site will T reach?

On each distinct preplant clock, forecast the next plant by round end
at either site or no plant. Locations are nearest approximate footprint
by routes from the recorded plant marker. Focus means greater T access
at the read. Columns are focus, other, none. These terms do not encode
intent or future site choice. Shared encoders treat both sites alike.
Sum each site's player representations separately per side. Forecast
T win conditional on each possible plant outcome and integrate over
the predicted distribution. Compare with the direct win head trained
on the same inputs. Controls shift C4 and kits or movement among live
teammates, or disable movement, sound or enemy pressure. Development.
Primary exploratory task is strict first preplant three-class Brier
of the full model vs removing motion from route histories.
"""

import time

import numpy as np
from gapfresh16 import rotate
from grovegrid16 import routes
from history16 import development
from iolitenet16 import SEEDS, F, fit, load, prepare, tensor, torch
from sugilitenet16 import OUT, SPLIT, add

MAIN = ("choice", "freeze", "shift")
TEST = ("peer", "reverse", "silent", "empty", "plain", "solo", "direct")


def path(s, k):
    return OUT / f"sugiliteplant-{s}-{k}-local.npz"


def locations(z):
    d = development()[0]
    _, u = np.unique(np.c_[z["r"], z["tick"]], axis=0, return_index=True)
    u = u[~z["post"][u]]
    with np.load(OUT / "fuseclock-local.npz") as f:
        r = f["r"]
        t = f["tick"]
        bomb = f["bomb"]
    dest = routes(d, r, bomb[:, None, None, :])[:, 0, 0]
    slot = np.full(len(d), 2)
    slot[r] = dest.argmin(1)
    tick = np.full(len(d), np.inf)
    tick[r] = t
    now = z["r"][u]
    lag = tick[now] - z["tick"][u]
    assert (lag > 0).all()
    label = slot[now]
    label = np.where(label == 2, 2, label != z["site"][u]).astype(int)
    y = d.win.to_numpy(float)[now]
    return u, lag, label, y


def input_data(z, u, k, base):
    n = len(u)
    live = z["pos"][u, 2, :, 5] > 0
    orient = z["order"][u]
    row = np.arange(n)[:, None]
    peer = rotate(live)
    items = z["items"][u]
    if k == "shift":
        items = items[row, peer] * live[..., None]
    if k == "plain":
        items = items * 0
    x, e = base if k != "silent" else prepare(z, "silent")
    actor = x[u].reshape(n, 10, -1).cpu().numpy()
    pressure = e[u].reshape(n, 10, 5, -1).amax(2).cpu().numpy()
    # Max encoder includes projected angles and opposing player state.
    if k == "empty":
        pressure *= 0
    time = z["time"][u, None]
    features = []
    for key in ("main", "alt"):
        route = z[key][u]
        d = route[..., 3]
        pulse = (route - d[..., None]) / 250
        if k == "peer":
            pulse = pulse[row, peer]
        if k == "reverse":
            pulse *= -1
        if k == "freeze":
            pulse *= 0
        near = np.exp(-d / 700)
        role = np.stack(
            np.broadcast_arrays(
                near,
                (d / 2500).clip(0, 2),
                d < 600,
                d < 240,
                time / 100,
                np.exp(-(115 - time).clip(0) / 18),
                near * items[..., 0],
                *items.transpose(2, 0, 1),
                *pulse.clip(-1, 1).transpose(2, 0, 1),
            ),
            axis=-1,
        )
        features.append(np.concatenate([actor, role, live[..., None]], -1)[row, orient])
    a = np.stack(features, 1) * live[row, orient][:, None, :, None]
    return tensor(a.astype("f")), tensor((pressure[row, orient] * live[row, orient][..., None]).astype("f"))


class Plan(torch.nn.Module):
    kind = "choice"

    def __init__(self, n, da, de):
        super().__init__()

        def weight(i, j, s=1.0):
            return torch.nn.Parameter(torch.randn(n, i, j, device="cuda") * (s / i**0.5))

        self.duel = weight(de, 24, 0.45)
        self.move = weight(da, 24)
        self.site = weight(48, 32, 0.8)
        self.match = weight(32, 32, 0.5)
        self.head = weight(32, 4, 0.4)
        self.bias = torch.nn.Parameter(torch.zeros(n, 1, 1, 4, device="cuda"))

    def forward(self, x, e):
        n, b = x.shape[:2]
        live = x[..., -1:] > 0
        h = (e.flatten(1, 2) @ self.duel).reshape(n, b, 1, 10, 24)
        v = (x.reshape(n, b * 20, -1) @ self.move).reshape(n, b, 2, 10, 24)
        h = F.silu(h + v) * live
        p = h.reshape(n, b, 2, 2, 5, 24).sum(4).reshape(n, b * 2, 48)
        u = F.silu(p @ self.site)
        peer = (u @ self.match).reshape(n, b, 2, 32).flip(2)
        full = u if self.kind == "solo" else u + peer.flatten(1, 2)
        return (F.dropout(full, 0.25, self.training) @ self.head).reshape(n, b, 2, 4) + self.bias


def logits(q):
    return F.pad(q[..., 0], (0, 1)), torch.cat([q[..., 1], q[..., 2].mean(2, keepdim=True)], 2), q[..., 3].mean(2)


def objective(q, y, _):
    p, w, a = logits(q)
    site = y[..., :3]
    win = y[..., 3]
    direct = F.softplus(a) - a * win
    plan = -(site * p.log_softmax(-1)).sum(-1)
    follow = ((F.softplus(w) - w * win[..., None]) * site).sum(-1)
    return (direct + (0 if Plan.kind == "direct" else plan + follow)).mean(1).sum()


def decode(q):
    p, w, a = logits(q)
    prob = p.softmax(-1)
    return torch.cat([prob, prob * w.sigmoid(), a.sigmoid()[..., None]], -1)


def main():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = True
    print(torch.cuda.get_device_name(), flush=True)
    z = add(load())
    u, _, label, y = locations(z)
    print(len(u), np.bincount(label), flush=True)
    goal = tensor(np.c_[np.eye(3)[label], y].astype("f"))
    base = prepare(z, "squad")
    for k in MAIN + TEST:
        Plan.kind = k
        args = (*input_data(z, u, k, base), goal)
        for s in SPLIT if k in MAIN else ("strict",):
            start = time.monotonic()
            q = torch.stack([fit(args, z[s][..., u], "long", seed, Plan, objective, decode) for seed in SEEDS]).mean(0)
            q = q.cpu().numpy()
            assert np.isfinite(q).all() and q.min() >= 0 and q.max() <= 1
            np.testing.assert_allclose(q[:, :3].sum(1), 1.0, atol=1.0e-6)
            assert (q[:, 3:6] <= q[:, :3] + 1e-6).all()
            np.savez(path(s, k), u=u, pred=q)
            print(s, k, round(time.monotonic() - start, 2), torch.cuda.max_memory_allocated() // 2**20, flush=True)


if __name__ == "__main__":
    main()
