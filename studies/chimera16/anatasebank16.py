"""Anatase. Joint labels for two quiet teammates after a gun death.

Adopt the exact Tanzanite nearest teammate pair. Freeze +32 ticks,
require both quiet and no estimated opposing screen at both endpoints.
Keep all clocks even if another shot never occurs. Look forward 96
ticks for a unique first firer within the pair, the first enemy they
hurt at or after their shot, whether they hurt before taking gun damage,
and survival. Give split credit to simultaneous first targets. Track
trade of a fallen first shooter by a gun teammate who survives through
the return within the same horizon. Targets never enter the features.
Development only. All player features in stable within-team order.
"""

import numpy as np
from tanzaniteview16 import OUT, dataset, load, partners, tracks
from willowfinvalue16 import CACHE

BANK = OUT / "anatasebank-dev-local.npz"
SPLIT = ("strict", "teams", "maps", "clean")


def folds(d, r):
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, g = np.unique(demo, return_index=True, return_inverse=True)
    arena = d["map"].to_numpy()[r[idx]]
    sets = {
        "strict": list(partners(d, r[idx], 0, "both", True)),
        "teams": list(partners(d, r[idx], 0, "both", False)),
        "maps": [(arena != name, arena == name) for name in np.unique(arena)],
    }
    with np.load(CACHE) as f:
        codes = f["codes"][r]
        clash = f["overlap"]
    out = {}
    for k in SPLIT:
        plan = []
        for tr, te in sets["strict" if k == "clean" else k]:
            u, b = tr[g], te[g]
            if k == "clean":
                u = u & (clash[np.unique(codes[b])].max(0)[codes] == 0)
            assert u.any() and b.any() and not (u & b).any()
            plan.append((u, b))
        out[k] = np.stack(plan, 1)
        assert (out[k][1].sum(0) == 1).all()
    return out


def future(z, log, order, labels):
    n = len(order)
    row = np.arange(n)[:, None]
    lo, hi = np.searchsorted(log[:, 0], [z["r"], z["r"] + 1])
    dealt = np.full((n, 2, 5), 999, np.int16)
    incoming = np.full((n, 2), 999, np.int16)
    killer = np.full((n, 10), 10, int)
    down = np.full((n, 10), 999, np.int16)
    for a, (l, h) in enumerate(zip(lo, hi, strict=True)):
        _, t, s, v, gun, kind, hp = log[l:h].T
        dt = t - z["tick"][a]
        active = (dt > 0) & (dt <= 96)
        death = active & (kind == 1) & (v >= 0)
        down[a, v[death]] = dt[death]
        valid = active & (gun == 1) & (s >= 0) & (v >= 0) & (s // 5 != v // 5)
        lost = valid & (kind == 1)
        killer[a, v[lost]] = s[lost]
        hit = valid & (kind == 0) & (hp > 0)
        for b, i in enumerate(z["i"][a]):
            okay = hit & (s == i) & (dt >= z["fire"][a, b])
            np.minimum.at(dealt[a, b], v[okay] % 5, dt[okay])
            incoming[a, b] = dt[hit & (v == i)].min(initial=999)
    i = z["i"]
    k = killer[row, i]
    other = k.clip(max=9)
    helper = killer[row, other]
    ret = down[row, other]
    trade = (k < 10) & (helper < 10) & (ret > down[row, i]) & (down[row, helper.clip(max=9)] > ret)
    dead = down[row, i] <= 96
    np.testing.assert_array_equal(dead, z["death"])
    first = labels["first"]
    delay = dealt.min(2)
    hit = first & (delay <= 96)
    ahead = hit & (delay < incoming)
    clean = ahead & ~dead
    who = hit[..., None] & (dealt == delay[..., None])
    weight = who / who.sum(2, keepdims=True).clip(1)
    y = np.stack([first, hit, ahead, clean, labels["long"], first & dead, first & trade], -1)
    print("totals", y.sum((0, 1)), who.sum(), flush=True)
    return dict(
        weights=weight.astype("f"),
        label=y,
        down=down[row, order],
        killer=killer[row, order],
        delay=delay,
        incoming=incoming,
        fire=z["fire"],
        win=z["win"],
    )


def build():
    d, z, x, y = dataset()
    e, log = load()
    pos = tracks(e)
    idx = {(r, c): j for j, (r, c) in enumerate(zip(e["r"], e["tick"], strict=True))}
    r = z["r"]
    ix = np.array([idx[k] for k in zip(r, z["tick"] - 32, strict=True)])
    n = len(r)
    order = (np.arange(10) + 5 * (z["i"][:, :1] // 5)) % 10
    row = np.arange(n)[:, None]
    p = pos[ix[:, None, None], np.array([3, 5, 7])[None, :, None], order[:, None, :]]
    assert (p[row, 2, z["i"] % 5, 5] > 0).all()
    print("positions", p.shape, "features", x["counts"].shape, flush=True)
    size = x["counts"].shape[2]
    a = dict(
        r=r,
        tick=z["tick"],
        i=z["i"],
        order=order,
        pos=p.astype("f"),
        time=e["seconds"][ix] + 0.5,
        initiator=e["i"][ix],
        fallen=e["j"][ix],
        team=z["team"],
        same=z["same"],
        activity=z["activity"],
        base=x["counts"].astype("f"),
        state=x["state"].astype("f"),
        bearing=x["full"][:, :, size:].astype("f"),
        peer=x["wrong"][:, :, size:].astype("f"),
    )
    return dict(**a, **future(z, log, order, y), **folds(d, r))


if __name__ == "__main__":
    z = build()
    assert len(z["r"]) == 14865
    for s in SPLIT:
        print(s, z[s].shape, z[s][0].sum(1).min())
    np.savez(BANK, **z)
