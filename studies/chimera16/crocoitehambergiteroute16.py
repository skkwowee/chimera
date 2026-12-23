"""Jointly forecast teammates' response to an opening kill, owner
survival and exposure. Frozen opening data and outgoing bearings only."""

import numpy as np
from crocoiteeuclasechoice16 import wrap
from crocoitehambergiteconflict16 import angle
from crocoitehambergitelocal16 import FILE as LOCAL
from crocoitehambergitelocal16 import LABEL, RAY, ROOT, development, fit, g, sample, torch
from crocoitekyanitenet16 import build

FILE = ROOT / "crocoitehambergiteroute-local.npz"
NAMES = [
    "hit",
    "kill",
    "lost",
    "return",
    "untraded",
    "hurt",
    "answer",
    "turn",
    "switch",
    "ally",
    "cross",
    "late",
    "die",
    "help",
    "together",
    "first",
]


def route(z, a):
    s = a["s"]
    q, u, k = a["q"], a["u"], a["killer"]
    i = s[q]
    assert (q == np.repeat(np.arange(len(s)), 4)).all()
    eye = z["x"][i, 8, u]
    owner = z["x"][i, 8, k]
    corpse = z["x"][i, 3, a["dead"]]
    theta = angle(eye, owner)
    j = (theta < 0).astype(int)
    y = a["y"]
    row = np.arange(len(i))
    toward = y[row, j, 0]
    away = y[row, 1 - j, 0]
    with np.load(RAY) as b, np.load(LABEL) as h:
        np.testing.assert_array_equal(s, b["s"])
        off = b["off"]
        vis = b["seen"][q, :, u, k] & (off[None] <= z["remaining"][i, None])
        ix = np.searchsorted(h["q"] * 100 + 10 * h["u"] + h["v"], q * 100 + 10 * u + k)
        np.testing.assert_array_equal(h["u"][ix], u)
        np.testing.assert_array_equal(h["v"][ix], k)
        lag = h["kill"][ix]
        back = h["back"][ix]
        hit = h["hit"][ix]
        engage = (hit < 999) | (back < 999)
        line = (vis & (off[None] > 32)).any(1)

        def partner(v):
            return np.repeat(v.reshape(-1, 4).sum(1), 4) - v > 0

        cross = (vis & (np.repeat(vis.reshape(len(s), 4, -1).sum(1), 4, axis=0) > 1) & (off[None] > 32)).any(1)
        die = (lag < 999).reshape(-1, 4).any(1)
        mate = partner(engage)
        labels = np.c_[
            y[:, 0, [3, 4, 5, 6, 7, 8, 9]],
            toward,
            away,
            partner(line),
            cross,
            (lag > 128) & (lag < 999),
            np.repeat(die, 4),
            mate & engage,
            partner(toward) & (toward > 0),
            hit < back,
        ]
        np.testing.assert_array_equal(labels[:, 10], y[:, 0, 2])

    def delta(h):
        past = z["x"][i, h, u]
        turn = wrap(eye[:, 3] - past[:, 3])
        return np.c_[turn * theta, abs(turn), turn * angle(eye, corpse)]

    action = np.c_[theta * angle(eye, corpse), abs(theta), delta(4), delta(6), delta(7)]
    return labels.astype("f"), action, ix, theta


def features(z, a):
    _, make = build(z)
    y, action, ix, theta = route(z, a)
    n = len(y)
    q, u, k = a["q"], a["u"], a["killer"]
    i = a["s"][q]
    ego = z["x"][i, 8, u, :3]
    owner = z["x"][i, 8, k, :3]
    rel = ego - owner
    unit = rel / np.linalg.norm(rel, axis=1, keepdims=True).clip(1)
    allies = np.arange(n).reshape(-1, 4)[q]
    others = allies[allies != np.arange(n)[:, None]].reshape(n, 3)
    dot = (unit[:, None] * unit[others]).sum(2)
    gap = np.linalg.norm(ego[:, None] - ego[others], axis=2)

    def design(mode):
        base = make(mode if mode in ("base", "reverse", "silent", "stale", "mute") else "full")[ix]
        move = action.copy()
        if mode == "still":
            move[:, 2:] = 0
        x = np.c_[base, move]
        pair = np.roll(others, 1, axis=1) if mode == "wrong" else others
        threat = np.c_[base[:, [0, 1, 2, 7, 8, 9, 10, 19, 20, 21, 22]], base[:, -12:-9], move]
        peers = threat[pair]
        geo = np.stack([dot, np.exp(-gap / 500)], 2)
        mix = np.c_[
            peers.mean(1), peers.max(1), (peers * geo[:, :, :1]).mean(1), (peers * geo[:, :, 1:]).mean(1), geo.mean(1)
        ]
        if mode == "solo":
            mix *= 0
        return np.c_[x, mix].astype("f")

    return y, design, theta


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(LOCAL) as a:
        y, design, theta = features(z, a)
        s = a["s"][a["q"]]
        out = dict(s=a["s"], q=a["q"], u=a["u"], y=y, theta=theta)
    print(y.sum(0), flush=True)
    inputs = {k: design(k) for k in ("full", "base", "reverse", "wrong", "mute", "solo", "still", "silent", "stale")}
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in [*inputs.items(), ("direct", inputs["full"])]:
            target = y.copy()
            if mode == "direct":
                target[:, 7:12] = 0
                target[:, 13:] = 0
            out[split + "_" + mode] = fit(x, target, tr[:, s], te[:, s], 739, True).sum(0)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
