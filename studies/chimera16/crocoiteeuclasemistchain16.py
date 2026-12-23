"""One-second killer choice, then conditional reply to each candidate."""

import numpy as np
from crocoiteeuclasejaderole16 import m
from crocoiteeuclasekiteguard16 import links, rotate
from crocoiteeuclasemistnet16 import DATA, OUT, SPLITS, fit, load, torch
from crocoitefeednet16 import events

FILE = OUT / "crocoiteeuclasemistchain-local.npz"


def features(b, z, a):
    q, p = a["q"], a["p"]
    s = b["s"]
    r = q[:, None]
    i = p[:, None]
    j = (1 - i // 5) * 5 + np.arange(5)
    x = z["x"][s, 4]
    live = b["alive"]
    now = links(x, z["view"][s, 3], live)
    before = links(z["x"][s, 1], z["view"][s, 0], live)
    dist = np.linalg.norm(x[r, i, :3] - x[r, j, :3], axis=2)
    own = now[r, i, j]
    enemy = now[r, j, i]
    count = events(dict(r=z["r"][s], t=z["t"][s]))
    fire = count("shot", -17, -1) > 0
    foot = count("step", -17, -1) > 0
    damage = count("give", -17, -1) > 0

    def repeat(v):
        return np.broadcast_to(v[:, None], j.shape)

    base = np.stack(
        [
            np.ones_like(dist),
            repeat(p < 5),
            repeat(x[q, p, 5] / 100),
            x[r, j, 5] / 100,
            repeat(x[q, p, 7] / 4500),
            x[r, j, 7] / 4500,
            repeat(p == b["killer"][q]),
            j == b["killer"][r],
            np.log1p(dist / 500),
            np.exp(-dist / 750),
            own,
            enemy,
            z["view"][s, 3][r, i, j],
            z["view"][s, 3][r, j, i],
            repeat(a["base"][:, 7]),
            repeat(a["base"][:, 8]),
        ],
        2,
    )
    ally = i // 5 * 5 + np.arange(5)
    peers = (ally != i) & live[r, ally]

    def help0(v, w):
        ix = q[:, None, None]
        aa = ally[:, :, None]
        ww = w[:, None, :]
        reach = np.exp(-np.linalg.norm(x[ix, aa, :3] - x[ix, ww, :3], axis=3) / 750) * peers[:, :, None]
        toward = v[ix, aa, ww] * peers[:, :, None]
        reverse = v[ix, ww, aa] * peers[:, :, None]
        return np.stack(
            [
                reach.max(1),
                toward.max(1),
                toward.sum(1),
                reverse.max(1),
                reverse.sum(1),
                (toward * fire[ix, aa]).max(1),
                (toward * foot[ix, aa]).max(1),
                (toward * damage[ix, aa]).max(1),
            ],
            2,
        )

    cue = np.stack(
        [
            fire[r, j],
            foot[r, j],
            damage[r, j],
            repeat(fire[q, p]),
            repeat(foot[q, p]),
            repeat(damage[q, p]),
            repeat(a["motion"][:, 0]),
        ],
        2,
    )
    common = np.concatenate([base, cue], 2)

    def add(v):
        return np.concatenate([common, v], 2)

    return dict(
        base=base,
        cue=common,
        full=add(help0(now, j)),
        wrong=add(help0(now, rotate(live)[r, j])),
        prior=add(help0(before, j)),
    )


def main():
    b, z, _, _ = load()
    with np.load(DATA) as f:
        a = dict(f)
    q, p = a["q"], a["p"]
    v = features(b, z, a)
    live = b["mask"][q, p]
    y = b["y"][q, p] & (a["lag"] <= 64)[:, None]
    occurred = y.any(1)
    np.testing.assert_array_equal(occurred, a["lag"] <= 64)
    peers = a["base"][:, 7] > 0
    assert peers[a["reply"]].all()
    out = {}
    for split in SPLITS:
        tr = b[split + "_tr"][:, q]
        te = b[split + "_te"][:, q]
        k = split + "_"
        for name in ("base", "cue", "full"):
            out[k + name + "_killer"] = fit(v[name], live, y, tr, te, penalty=8, iterations=30, limit=1.25)
            print(split, name, torch.cuda.max_memory_allocated())
        for name, x in v.items():
            pred = np.zeros(live.shape)
            for learn, test in zip(tr, te, strict=True):
                train = learn & occurred & peers
                design = x[train][y[train]]
                beta = m.logistic(design, a["reply"][train].astype(float), penalty=8)
                pred[test] = m.expit(x[test] @ beta)
            out[k + name + "_conditional"] = pred * live * peers[:, None]
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
