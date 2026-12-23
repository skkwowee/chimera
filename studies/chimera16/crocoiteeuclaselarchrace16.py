"""First gun damage among a focal player, the chosen rival and other allies."""

import numpy as np
from crocoiteeuclaselarchnet16 import DATA, OUT, SPLITS, fit, load, torch

FILE = OUT / "crocoiteeuclaselarchrace-local.npz"


def design(a, name):
    base = a["base"]
    cover = a["full"]
    if name in ("wrong", "stale"):
        cover = a[name]
    if name == "dry":
        base = a["wall"]
        cover = a["dry"]
    n = len(base)
    shared = np.broadcast_to(base[:, None, :], (n, 3, base.shape[1]))
    identity = np.broadcast_to(np.eye(3), (n, 3, 3))
    # Three candidate gun contacts share direction-aware features.
    own, enemy = base[:, 12:14].T
    help0 = np.zeros(n) if name in ("base", "near") else cover[:, 1]
    threat = np.zeros(n) if name in ("base", "near") else cover[:, 3]
    proximity = np.zeros(n) if name == "base" else cover[:, 0]
    direct = np.exp(-500 * np.expm1(base[:, 1]) / 750)
    point = np.stack([help0, enemy, own], 1)
    reverse = np.stack([threat, own, enemy], 1)
    reach = np.stack([proximity, direct, direct], 1)
    terms = [identity, point[:, :, None], reverse[:, :, None], reach[:, :, None], shared]
    if name not in ("base", "near"):
        terms.extend(
            [np.broadcast_to(cover[:, None], (n, 3, 5)), identity * point[:, :, None], identity * reverse[:, :, None]]
        )
    if name in ("move", "cue", "late", "peer"):
        motion = a["move"]
        terms.extend(
            [
                np.broadcast_to(motion[:, None], (n, 3, motion.shape[1])),
                identity * motion[:, None, 0:1],
                identity * motion[:, None, 7:8],
            ]
        )
    if name in ("cue", "late", "peer"):
        sound = a[dict(cue="recent", late="old", peer="recent_wrong")[name]]
        terms.append(np.broadcast_to(sound[:, None], (n, 3, sound.shape[1])))
    return np.concatenate(terms, 2)


def main():
    b, z, d, plan = load()
    with np.load(DATA) as f:
        a = dict(f)
    out = {}
    y = a["first"]
    live = np.ones_like(y)
    live[:, 0] = a["peers"].any(1)
    for split in SPLITS:
        tr = b[split + "_tr"][:, a["q"]] & ~a["tied"]
        te = b[split + "_te"][:, a["q"]]
        for name in ("base", "near", "full", "wrong", "stale", "dry", "move", "cue", "late", "peer"):
            x = design(a, name)
            p = fit(x, live, y, tr, te, penalty=8, iterations=30, limit=1.25)
            assert (p.sum(1) <= 1 + 1e-9).all() and np.isfinite(p).all()
            out[split + "_" + name] = p
            print(split, name, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
