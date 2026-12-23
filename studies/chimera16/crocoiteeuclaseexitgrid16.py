"""Align each survivor to five rival slots and four projection clocks.
Future contacts, deaths and exits are labels only."""

import numpy as np
from crocoiteeuclasepathexchange16 import FILE as ACTOR
from crocoiteeuclasepathexchange16 import OUT
from crocoiteeuclasepathpair16 import FILE as PAIR
from crocoiteeuclasepathpair16 import RAYS, ROOT, WALL, events, rotate, sample
from crocoitephenakiteroll16 import RAW, RAY

FILE = ROOT / "crocoiteeuclaseexitgrid-local.npz"
NAMES = [
    "kill",
    "dead",
    "loss",
    "contact",
    "hit",
    "safe",
    "trade",
    "multi",
    "exit",
    "held",
    "drop",
    "third",
    "bite",
    "new",
    "turn",
]


def main():
    z = sample()
    with np.load(RAYS) as a, np.load(WALL) as w, np.load(ACTOR) as b, np.load(PAIR) as p:
        s, q, j = a["s"], a["q"], a["j"]
        x = a["now"]
        t, u = np.where(x[:, :, 5] > 0)
        for key, v in (("s", s), ("q", q[t]), ("j", j[t]), ("u", u)):
            np.testing.assert_array_equal(v, b[key])
        v = 5 * (1 - u[:, None] // 5) + np.arange(5)
        live = x[t[:, None], v, 5] > 0
        ix, slot = np.where(live)
        for key, val in (("q", q[t[ix]]), ("j", j[t[ix]]), ("u", u[ix]), ("v", v[ix, slot])):
            np.testing.assert_array_equal(val, p[key])
        pair = np.zeros((len(t), 5, 10), "f")
        pair[ix, slot] = p["y"]
        y = b["y"]
        lag = b["lag"]
        line = w["line"][:, :4]
        gaze = w["angle"][:, :4]
        seen = line & (gaze <= 45) & (x[:, None, :, 14, None] <= 0)
    with np.load(RAW) as b, np.load(RAY) as c, np.load(OUT / "popfire-local.npz") as f:
        end = b["x"][q[t], 4 * j[t] + 8, u]
        later = c["seen"][q[t], 4 * j[t] + 8, :, u]
        rnd, tick, src, dst, gun, kind, hp = f["events"].T
    clock = (
        (100 * z["r"][s[q], None].astype(np.int64) + np.arange(10)) * 10**7 + z["t"][s[q], None] + 32 * (1 + j[:, None])
    )
    legal = (gun == 1) & (src >= 0) & (dst >= 0) & (src // 5 != dst // 5)

    def lookup(mask, who, offset=0):
        k = legal & mask
        keys = np.sort((rnd[k].astype(np.int64) * 100 + who[k]) * 10**7 + tick[k])
        ref = clock[t, u]
        return np.r_[keys, 10**18][np.searchsorted(keys, ref + offset, "right")] - ref

    kill = lookup(kind == 1, src)
    hurt = lookup(((kind == 0) & (hp > 0)) | (kind == 1), dst, kill.clip(max=64))
    frag = kill <= 64
    survive = end[:, 5] > 0
    assert np.array_equal(frag, y[:, 0])
    np.testing.assert_allclose(1 - end[:, 5] / x[t, u, 5], y[:, 2])
    multi = pair[:, :, 0].sum(1) > 1
    labels = np.c_[
        y[:, [0, 1, 2, 9, 8, 3, 4]],
        multi,
        frag & survive & ~later.any(1),
        frag & survive & later.any(1),
        frag & ~survive,
        frag & (hurt <= 64),
        y[:, 2] > 0,
        y[:, [13, 12]],
    ].astype("f")
    count = events(z)
    cues = np.stack([count(name, h - 16, h, clock) > 0 for name in ("shot", "step", "take") for h in (0, -16, -32)], 2)
    perm = rotate(x[:, :, 5] > 0)
    support = seen.sum(2)
    edge = []
    for i, k in ((u[ix], v[ix, slot]), (v[ix, slot], u[ix])):
        r = t[ix]
        a = x[r, i]
        cols = [a[:, 5], a[:, 6], a[:, 7], a[:, 8].clip(0, 30), a[:, 9], a[:, 10], a[:, 11], a[:, 14] > 0]
        cols.extend(cues[r, i].T)
        for h in range(4):
            aim = gaze[r, h, i, k]
            view = seen[r, h, i, k]
            help_count = support[r, h, k] - view
            cols.extend([line[r, h, i, k], view, aim, np.exp(-aim / 12), view * np.exp(-aim / 12), help_count])
        edge.extend(cols)
    d = np.linalg.norm(x[t[ix], u[ix], :3] - x[t[ix], v[ix, slot], :3], axis=1)
    edge.extend([np.log1p(d), np.exp(-d / 600), u[ix] < 5, j[t[ix]]])
    values = np.zeros((len(t), 5, len(edge)), "f")
    values[ix, slot] = np.column_stack(edge)
    order = perm[t[:, None], v] % 5
    assert np.all(np.take_along_axis(live, order, axis=1) == live)
    overlap = (seen[t, :, u].any(1) | seen.transpose(0, 1, 3, 2)[t, :, u].any(1)).sum(1)
    print(values.shape, labels.sum(0), np.bincount(overlap))
    np.savez(
        FILE,
        s=s,
        q=q[t],
        j=j[t],
        u=u,
        t=t,
        v=v,
        live=live,
        x=values,
        y=labels,
        order=order,
        pair=pair,
        overlap=overlap,
        lag=lag,
        kill=kill,
        hurt=hurt,
    )


if __name__ == "__main__":
    main()
