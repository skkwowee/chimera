"""Model possible helpers conditional on each first pair using only pre-read features."""

import numpy as np
from crocoiteeuclasedriftslot16 import rotate
from crocoiteeuclaseinletchoice16 import ALLOW, INDEX, SPLITS, G, T, V, data, gpu, load, solve, store

TAGS = ("state", "space", "aim", "ray", "flash", "response", "wrong", "stale", "reverse")


def bank():
    with np.load(store("field")) as a:
        h = dict(a)
    f = data()
    h["action"] = f["action"]
    h["health"] = f["state"][:, :, 4]
    h["edge"] = f["edge"]
    return h


def context(h, r, j):
    # Every second duel has one helper from the fallen player's team and one opponent.
    ix = r[:, None]
    mate = np.where(V[j, None] < 5, G[T], V[T])
    foe = np.where(V[j, None] < 5, V[T], G[T])
    kill = G[j, None]
    fallen = V[j, None]
    involvement = foe == kill
    alive = h["alive"][r] & (np.arange(10) != fallen)
    swap = rotate(alive)
    other = swap[np.arange(len(r))[:, None], mate]

    def edge(src, dst):
        return 5 * dst + src % 5

    a = edge(mate, foe)
    b = edge(foe, mate)
    scale = h["decay"][r]

    def close(src, dst):
        dx = h["point"][ix, src] - h["point"][ix, dst]
        return np.exp(-np.linalg.norm(dx, axis=2) / 600)

    cover = close(mate, fallen)
    near = close(foe, kill)
    engage = h["near"][ix, a]
    live = h["action"]
    base = np.dstack(
        [
            involvement * 3,
            h["health"][ix, a],
            h["health"][ix, b],
            live[ix, a, :8],
            live[ix, b, :8],
            h["edge"][ix, a, :4],
        ]
    )
    space = np.dstack([base, scale * cover, scale * near, scale * engage, scale * cover * involvement])

    def add(which, stale=False, late=False):
        u = edge(which, foe)
        v = edge(foe, which)

        def pair(key):
            return np.dstack([h[key][ix, u], h[key][ix, v]]) * scale[:, :, None]

        focus = pair("old" if stale else "focus")
        aim = np.dstack([space, focus, focus * involvement[:, :, None]])
        sight = pair("view")
        smoke = pair("smoke")
        ray = np.dstack([aim, sight, smoke, sight * focus])
        flash = np.dstack([ray, pair("clarity"), pair("clarity") * sight * focus, pair("ready") * focus])
        turn = pair("change")
        cue = h["cue"][ix, u]
        own = live[ix, u, :8]
        y = own[:, :, :4] if late else own[:, :, 4:]
        z = live[ix, j[:, None], 4:8] if late else live[ix, j[:, None], :4]
        response = np.dstack(
            [flash, turn, turn[:, :, :1] * cue, y * z, y * involvement[:, :, None], y * focus[:, :, :1]]
        )
        return aim, ray, flash, response

    aim, ray, flash, response = add(mate)
    return dict(
        state=base,
        space=space,
        aim=aim,
        ray=ray,
        flash=flash,
        response=response,
        wrong=add(other)[-1],
        stale=add(mate, True)[-1],
        reverse=add(mate, late=True)[-1],
    )


def main():
    b, _, _, _ = load()
    f = data()
    h = bank()
    r, u = np.where(f["follow"] & f["keep"][:, None])
    j = f["labels"][r, 0]
    mask = gpu(f["mask"][r][:, T] & ALLOW[j][:, T]).bool()
    y = gpu(np.eye(25)[INDEX[u]])
    out = {}
    for name, x in context(h, r, j).items():
        assert np.isfinite(x).all()
        for split in SPLITS:
            tr = b[split + "_tr"][:, r]
            out[split + "_" + name] = np.vstack(
                [solve(gpu(x), mask, y, a) for a in np.array_split(tr, (len(tr) + 7) // 8)]
            )
        print(name)
    np.savez(store("helper"), **out)


if __name__ == "__main__":
    main()
