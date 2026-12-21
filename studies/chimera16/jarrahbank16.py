"""Jarrah · features of a possible return kill given a putative first kill.

Keep all Iroko development clocks. One record per living victim and
opposing killer, aligned to the 50 opening probabilities. Each record
scores the five players on the victim's side. Mask the victim and the
absent slots. Use the actual opening link only to select targets and fit
the conditional training distribution. Evaluation integrates every
possibility regardless of whether a casualty subsequently happens.
Player targets begin strictly after the actual first casualty. No
forecast takes realized contact, opponent information from the future,
or the actual first kill as input. All features are spectator-only.

Cached on device only. Arrays below have an opposing killer k, victim v
and possible responder j. The first 16 columns describe the duel. Next
32 are responder against killer, then 8 projected lines, 8 movement and
inventory, 8 action, 8 listener, 8 friendly and angular spacing and
8 independent opponent pressure. Estimated sounds are anonymous. Cues
and projected movement cannot establish player awareness or intent.
"""

import numpy as np
import torch
from estuarygrid16 import read
from estuarynet16 import DEVICE, tensor
from history16 import OUT
from irokobank16 import BANK, K, V

AUX = ("fire", "contact", "deal", "fall")


def labels(t, ix, v, k):
    e = np.load(OUT / "popfire-local.npz")["events"]
    rows = t["g"][ix]
    lo, hi = np.searchsorted(e[:, 0], [rows, rows + 1])
    out = np.zeros((len(ix), 10, 4), "f")
    for a, b in enumerate(ix):
        _, tick, i, j, gun, kind, dmg = e[lo[a] : hi[a]].T
        lag = tick - t["clock"][b]
        after = (lag > t["delay"][b]) & (lag <= 192) & (i >= 0) & (gun == 1)
        fire = after & (kind == 2)
        hit = after & (kind == 0) & (j >= 0) & (dmg > 0) & (i // 5 != j // 5)
        out[a, i[fire], 0] = 1
        out[a, i[hit], 1] = 1
        out[a, j[hit], 1] = 1
        out[a, i[hit & (j == k[a])], 2] = 1
        out[a, :, 3] = t["lag"][b] <= 192
    return out[np.arange(len(ix))[:, None], v[:, None] // 5 * 5 + np.arange(5)]


def cache(t):
    z = read()
    np.testing.assert_array_equal(z["row"], t["r"])
    live = t["live"]
    b, u = np.where(live[:, V] & live[:, K])
    order = np.full((len(live), 50), -1)
    order[b, u] = np.arange(len(b))
    ix = np.flatnonzero(t["author"] >= 0)
    v = t["start"][ix] // 2
    k = 5 * (1 - v // 5) + t["author"][ix]
    obs = order[ix, 5 * v + k % 5]
    assert (obs >= 0).all()
    y = tensor(labels(t, ix, v, k))
    q = tensor(np.c_[t["start"][ix] % 2, t["reply"][ix], np.isin(t["end"][ix], [2, 5])])
    h = tensor(z["x"][:, [0, 1, 3, 4, 5], :, :3])
    a = tensor(t["state"])
    own = tensor(live)
    # Candidate j is the attacking slot in this reverse edge array.
    state = a[
        ..., [0, 2, 3, 4, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 29, 30]
    ]
    edge = torch.cat([state, tensor(t["old"][..., [2, 3, 4, 5, 6]])], -1)
    action = tensor(t["action"])
    sound = tensor(t["heard"].reshape(len(live), 10, 8).astype("f"))
    motion = torch.cat([tensor(t["move"]), tensor(t["kit"][..., [2, 3, 4, 5]])], -1)
    line = tensor(t["forward"])
    back = tensor(t["back"])
    site = tensor(t["site"])
    peer = tensor(t["peer"])
    # Possible attacks against each player from the four other enemies.
    opposing = (0.25 + a[..., 2]) * (a[..., 9] + 0.5 * line[..., 0] + 0.25 * a[..., 0])
    slots = torch.arange(5, device=DEVICE)
    x = torch.empty((len(b), 5, 96), device=DEVICE, dtype=torch.float16)
    alt = torch.empty((len(b), 5, 8), device=DEVICE, dtype=torch.float16)
    valid = torch.empty((len(b), 5), device=DEVICE, dtype=torch.bool)
    wrong = torch.empty((len(b), 5), device=DEVICE, dtype=torch.long)
    for start in range(0, len(b), 40000):
        s = slice(start, start + 40000)
        r = tensor(b[s])
        v = tensor(V[u[s]])
        k = tensor(K[u[s]])
        j = v[:, None] // 5 * 5 + slots
        scope = (r[:, None], j)
        valid[s] = own[scope] & (j != v[:, None])
        wrong[s] = peer[scope] % 5
        pos = h[r, -1]
        who = pos[torch.arange(len(r), device=DEVICE), v][:, None]
        src = pos[torch.arange(len(r), device=DEVICE), k][:, None]
        ally = h[r[:, None], -1, j]

        def dist(v):
            return torch.linalg.vector_norm(v, dim=-1)

        def dot(a, b):
            return (a * b).sum(-1) / ((dist(a) * dist(b)).clamp(min=1))

        before = dist(h[r[:, None], 1, j] - h[r, 1, v][:, None])
        sep = dist(ally - who)
        angle = dot(ally - src, who - src)
        reach = dist(ally - src) - dist(who - src)
        rel = torch.stack(
            [
                torch.exp(-sep / 400),
                ((before - sep) / 100).clamp(-2, 2),
                angle,
                torch.exp((angle - 1) * 20),
                dot(who - ally, src - ally),
                dot(ally - who, src - who),
                (reach / 800).clamp(-2, 2),
                (ally[:, :, 2] - who[:, :, 2]).abs().clamp(max=150) / 100,
            ],
            -1,
        )
        risk = opposing[scope] * (slots != k[:, None, None] % 5)
        danger = opposing[r, k][:, None, :] * (slots != v[:, None, None] % 5) * (slots != j[:, :, None] % 5)
        cover = torch.stack(
            [
                risk.max(-1).values,
                risk.sum(-1),
                danger.max(-1).values,
                danger.sum(-1),
                (risk > 0.5).float().sum(-1),
                (danger > 0.5).float().sum(-1),
                (risk > 0.1).float().sum(-1),
                (danger > 0.1).float().sum(-1),
            ],
            -1,
        )
        p = (r, v, k % 5)
        duel = torch.cat([a[p][:, [0, 2, 3, 9, 10, 13, 15, 16, 18, 19, 24, 26]], site[p][:, [2, 3, 6, 7]]], -1)
        x[s] = torch.cat(
            [
                duel[:, None].expand(-1, 5, -1),
                edge[r, k],
                line[r, k],
                motion[scope],
                action[scope],
                sound[scope],
                rel,
                cover,
            ],
            -1,
        )
        alt[s] = back[r, k]
    assert torch.isfinite(x).all()
    event = tensor(obs)
    mask = valid[event]
    assert (mask.gather(1, q[:, 1:2].clamp_max(4))[:, 0] | (q[:, 1] == 5)).all()
    return (x, alt, wrong, valid), (event, y, q, ix), (b, u)


def inputs(data, key):
    x, alt, wrong, valid = data
    if key in ("role", "pool", "flat", "single", "noslot"):
        return x
    f = x.clone()
    if key == "flip":
        f[:, :, 48:56] = alt
    if key == "mute":
        f[:, :, 72:80] = 0
    if key == "earlier":
        f[:, :, 72:80] = x[:, :, [72, 73, 72, 73, 76, 77, 76, 77]]
    if key == "still":
        f[:, :, 48:60] = 0
        f[:, :, 81] = 0
    if key == "bare":
        f[:, :, 80:] = 0
    if key == "side":
        f[:, :, 16:] = 0
    if key == "other":
        f[:, :, 16:] = x[:, :, 16:].gather(1, wrong[..., None].expand(-1, -1, 80))
    if key == "no_eye":
        f[:, :, [22, 23, 24, 25, 45, 46]] = 0
    if key == "team":
        p = (x[:, :, 72:80].float() * valid[:, :, None]).sum(1) / valid.sum(1, keepdim=True).clamp(min=1)
        f[:, :, 72:80] = p[:, None]
    return f


if __name__ == "__main__":
    with np.load(BANK) as f:
        t = dict(f)
    data, (event, y, q, ix), (b, u) = cache(t)
    print(len(ix), len(b), y.sum((0, 1)), q.sum(0), data[-1][event].sum())
