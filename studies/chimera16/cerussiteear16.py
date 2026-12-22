"""Cerussite. Friendly routes and estimated gun and step reports.

Condition on shared friendly telemetry and public counts as in Lazulite.
Only live friend-to-friend paths enter the support block. Separately
test anonymous recent sound flags using either straight range or a
heuristic half-route half-straight distance. At each read, take the
nearest live origin with a matching emission in the preceding half second.
Veto when any friendly origin including self qualifies. Never pass source
identity, enemy position, count or path length to the model. These are
demo proxies, without an acoustic model or confirmed perception.
Primary strict first early action Brier vs straight sound. Development.
"""

import numpy as np
from apatiteear16 import design as team
from cerussitenet16 import cache, rotate, tensor
from lazuliteear16 import OUT, Listen, decode, objective, run, target, torch

MAIN = ("range", "straight", "peer")
TEST = ("air", "blank", "none", "close", "gun", "step", "noeye", "fixed", "direct")


def path(s, k):
    return OUT / f"cerussiteear-{s}-{k}-local.npz"


def design(z, b, k):
    x, e = team(z, b, k if k in ("noeye", "fixed", "none") else "team")
    nav = cache(z, b)
    n = len(x)
    row = np.arange(n)[:, None]
    live = b["live"]
    slot = np.arange(10)
    me = slot[:, None]
    ally = 5 * (me // 5) + np.arange(5)
    route = nav["direct"] if k == "air" else nav["road"]
    d = route[:, 2, me, ally]
    change = (route[:, 0, me, ally] - d).clip(-250, 250) / 250
    rel = np.stack([d.clip(max=3000) / 1500, d < 500, np.exp(-d / 700), change], -1).reshape(n, 2, 5, 5, -1)
    if k == "blank":
        rel *= 0
    add = tensor(rel.astype("f")) * e[..., -1:]
    report = z["reports"][b["u"]][row, z["order"][b["u"]]]
    near = nav["direct"][:, 2]
    rival = slot // 5 != me // 5
    valid = live[:, :, None] & live[:, None, :]
    distance = near if k == "straight" else 0.5 * (near + nav["road"][:, 2])
    flags = []
    for j, radius in enumerate((2000, 1100)):
        mask = valid & report[:, None, :, j].astype(bool)

        def band(r, mask=mask):
            candidate = mask & (distance <= r)
            return (candidate & rival).any(2) & ~(candidate & ~rival).any(2)

        block = np.stack([band(radius), band(0.6 * radius)], 2)
        if k in ("none", "close") or (j == 0 and k == "step") or (j == 1 and k == "gun"):
            block = block * 0
        if k == "peer":
            block = block[row, rotate(live)]
        flags.append(block)
    sound = tensor(np.concatenate(flags, 2).reshape(n, 2, 5, -1).astype("f"))
    return torch.cat([x[..., :-1], sound, x[..., -1:]], -1), torch.cat([e[..., :-1], add, e[..., -1:]], -1)


def output(b, s, k, q):
    assert q[..., :60].reshape(len(q), 2, 6, 10).sum(-1).max() <= 1.00001
    np.savez(path(s, k), u=b["u"], pred=np.rint(q * 65535).astype("u2"))


if __name__ == "__main__":
    run(Listen, target, objective, decode, MAIN, TEST, design, output, short=True)
