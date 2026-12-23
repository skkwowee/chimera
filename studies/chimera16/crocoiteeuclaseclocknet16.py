"""Compete first friendly hit across sources and half-second windows."""

import numpy as np
from crocoitecostnet16 import rotate
from crocoiteeuclasepeelresponse16 import (
    GRID,
    KIT,
    PAIRS,
    RAYS,
    ROOT,
    SEEDS,
    development,
    fit,
    g,
    inputs,
    sample,
    targets,
    torch,
)

FILE = ROOT / "crocoiteeuclaseclocknet-local.npz"
MODES = ("joint", "direct", "freeze", "wrong", "solo", "stale", "hazard", "late")


def features(a, b, kit, ray):
    packed = inputs(a, b, kit, ray["now"][:, :, :3])
    x = packed["full"]
    ok = a["aid"]
    q = a["ix"]
    t = b["t"]
    lookup = np.full((max(t) + 1, 10), -1)
    lookup[t, b["u"]] = np.arange(len(t))
    rows = lookup[t[q, None], a["mate"]]
    assert np.all((b["v"][rows, a["h"][:, None]] == a["rival"][:, None]) | ~ok)
    d = (x.shape[-1] - 4) // 2
    frozen = x.copy()
    for start in (0, d):
        for offset in (17, 58):
            h = start + offset
            frozen[:, :, h + 6 : h + 24] = np.tile(x[:, :, h : h + 6], (1, 1, 3))
    swapped = x.copy()
    swapped[:, :, d:] = np.take_along_axis(x[:, :, d:], rotate(ok)[:, :5, None], axis=1)
    return dict(joint=x, freeze=frozen, wrong=swapped, solo=packed["duel"], stale=packed["stale"])


def prepare(a):
    y = targets(a)
    early = y[:, :, 2]
    late = y[:, :, 0] - early
    assert (late >= 0).all()
    lag = a["hit_ally"]
    # one six-task vector per player. Disjoint bins for contact,
    # removal, surviving contact, trading and beating each participant.
    death = a["kill_enemy"][:, None]
    kill = a["kill_ally"]
    hit = lag == lag.min(1, keepdims=True)
    mask = hit & (lag <= 64)
    label = np.stack(
        [y[:, :, 0], y[:, :, 1], y[:, :, 6], y[:, :, 5], y[:, :, 7], y[:, :, 0] * (lag < a["hit_enemy"][:, None])], 2
    )
    assert np.all((label[:, :, 0] > 0) == mask)
    when = np.stack([lag, kill, lag, kill - death, lag, lag], 2)
    joint = np.stack([label * (when <= 32), label * (when > 32)], 2)
    assert np.allclose(joint[:, :, :, 0], np.stack([early, late], 2))
    return joint.astype("f")


def expanded(x):
    group = np.array([-1, 1], dtype="f")[None, None, :, None]
    both = np.broadcast_to(x[:, :, None, :], (*x.shape[:2], 2, x.shape[2]))
    return np.concatenate([both, both * group * 0.5, np.ones_like(both[:, :, :, :1]) * group], 3).reshape(
        len(x), 10, -1
    )


def predict(x, y, ok, tr, te):
    ps = []
    for seed in SEEDS:
        logits = fit(x, y, ok, tr, te, seed)
        odds = np.exp(logits.astype(float)) * ok[:, :, None]
        ps.append(odds / (1 + odds.sum(1, keepdims=True)))
    return np.mean(ps, axis=0).astype("f")


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    d = development()[0]
    with np.load(PAIRS) as a, np.load(GRID) as b, np.load(KIT) as kit, np.load(RAYS) as ray:
        xx = features(a, b, kit, ray)
        i = a["s"][a["q"]]
        y = prepare(a)
        ok = a["aid"]
    print(y.sum((0, 1)), flush=True)
    out = dict(y=y)
    for split, (train, test) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        tr, te = train[:, i], test[:, i]
        for mode in MODES:
            x = xx.get(mode, xx["joint"])
            if mode in ("hazard", "late"):
                lab = y[:, :, :, 0]
                if mode == "hazard":
                    one = predict(x, lab[:, :, :1], ok, tr, te)
                    two = predict(x, lab[:, :, 1:], ok, tr & ~lab[:, :, 0].any(1), te)
                    pred = np.concatenate([one, two * (1 - one.sum(1, keepdims=True))], 2)
                else:
                    pred = predict(x, lab, ok, tr, te)
            else:
                lab = y.reshape(len(y), 10, -1).copy()
                if mode == "direct":
                    lab[:, :, 1:] = 0
                pred = predict(expanded(x), lab, ok.repeat(2, 1), tr, te).reshape(y.shape)
            out[split + "_" + mode] = pred
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
