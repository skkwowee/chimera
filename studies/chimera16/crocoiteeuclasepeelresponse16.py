"""Competing support sources. First friendly gun hit and counter-kill of
the projected threat, with simultaneous sources sharing credit."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoiteeuclasechainnet16 import fit
from crocoiteeuclaseexitgrid16 import RAYS
from crocoiteeuclasefirenet16 import SEEDS, development, g, torch
from crocoiteeuclaseonsetgun16 import design
from crocoiteeuclasepeelpairs16 import FILE as PAIRS
from crocoiteeuclasepeelpairs16 import GRID, KIT, ROOT, sample

FILE = ROOT / "crocoiteeuclasepeelresponse-local.npz"
MODES = ("full", "direct", "duel", "bare", "stale", "wrong")
NAMES = ["assist", "remove", "early", "prevent", "return", "trade", "survive", "before"]


def targets(a):
    hit, kill = a["hit_ally"], a["kill_ally"]
    damage, death = a["hit_enemy"][:, None], a["kill_enemy"][:, None]

    def first(lag, ok):
        z = (lag == lag.min(1, keepdims=True)) & ok
        return z / z.sum(1, keepdims=True).clip(1)

    y = np.stack(
        [
            first(hit, hit <= 64),
            first(kill, kill <= 64),
            first(hit, hit <= 32),
            first(kill, (kill <= 64) & (kill < damage)),
            first(hit, (damage < hit) & (hit <= 64)),
            first(kill, (death <= 64) & (kill > death) & (kill <= death + 128)),
            first(hit, (hit <= 64) & (a["actor_y"][:, 1, None] == 0)),
            first(hit, (hit <= 64) & (hit < a["hit_self"][:, None])),
        ],
        2,
    )
    assert not y[~a["aid"]].any()
    return y.astype("f")


def inputs(a, b, kit, pos):
    r, actor, mates, rival = a["r"], a["actor"], a["mate"], a["rival"]
    t, u = b["t"], b["u"]
    lookup = np.full((len(pos), 10), -1)
    lookup[t, u] = np.arange(len(t))
    row = lookup[r[:, None], mates]
    idx = a["ix"]
    col = a["h"]
    ok = a["aid"]
    assert (row[ok] >= 0).all()
    np.testing.assert_array_equal(b["v"][idx, col], rival)
    base = design(b, kit, "combined")
    own = base[idx, col]
    ally = base[row, col[:, None]]
    lagged = design(b, kit, "past")[row, col[:, None]]
    point = pos[r[:, None], mates]
    origin = pos[r, actor, None]
    loc = pos[r, rival, None]

    def length(x):
        return np.linalg.norm(x, axis=2).clip(1)

    def unit(x):
        return x / length(x)[:, :, None]

    angles = (unit(point - loc) * unit(origin - loc)).sum(2).clip(-1, 1)
    gap = length(point - origin)
    extra = np.stack([np.log(gap) - 6, np.exp(-gap / 500), angles, np.exp(-np.arccos(angles) * 4)], 2)
    order = rotate(ok)[:, :5]
    assert np.array_equal(np.take_along_axis(ok, order, 1), ok)
    block = np.broadcast_to(own[:, None], ally.shape)

    def build(mode):
        context = block.copy()
        x = ally.copy()
        relation = extra.copy()
        if mode == "duel":
            context *= 0
        if mode in ("duel", "simple"):
            relation *= 0
        if mode == "bare":
            for offset in (0, 41):
                for d in (8, 9, 10, 13, 16):
                    x[:, :, offset + d] = 0
                    context[:, :, offset + d] = 0
        if mode == "stale":
            x[:, :, :17] = lagged[:, :, :17]
        if mode == "wrong":
            x[:, :, :17] = np.take_along_axis(x[:, :, :17], order[:, :, None], axis=1)
        if mode == "motion":
            for offset in (17, 58):
                for h in (6, 12, 18):
                    x[:, :, offset + h : offset + h + 6] = x[:, :, offset : offset + 6]
        values = np.concatenate([context, x, relation], 2).astype("f")
        values[~ok] = 0
        return values

    return {k: build(k) for k in MODES}


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(PAIRS) as a, np.load(GRID) as b, np.load(KIT) as kit, np.load(RAYS) as ray:
        xx = inputs(a, b, kit, ray["now"][:, :, :3])
        i = a["s"][a["q"]]
        y = targets(a)
        ok = a["aid"]
    print(y.sum((0, 1)), flush=True)
    out = dict(y=y)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode, x in xx.items():
            lab = y.copy()
            if mode == "direct":
                lab[:, :, 2:] = 0
            forecasts = []
            for seed in SEEDS:
                logits = fit(x, lab, ok, tr[:, i], te[:, i], seed)
                odds = np.exp(logits.astype(float)) * ok[:, :, None]
                forecasts.append(odds / (1 + odds.sum(1, keepdims=True)))
            out[split + "_" + mode] = np.mean(forecasts, axis=0).astype("f")
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
