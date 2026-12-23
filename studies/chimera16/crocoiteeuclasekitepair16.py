"""Competing CT threats to the current carrier, conditioned on actual and sham support."""

import numpy as np
from crocoiteeuclasekitedata16 import OUT, load
from crocoiteeuclasekiteguard16 import SPLITS, degrees, fit, links, rotate, torch

FILE = OUT / "crocoiteeuclasekitepair-local.npz"


def features(z, sight, i=3):
    x = z["x"][:, i]
    idx = np.arange(len(x))
    w = z["w"]
    live = x[:, :, 5] > 0
    enemy = live[:, 5:]
    other = live[:, :5] & (np.arange(5) != w[:, None])
    wrong = rotate(live)[:, 5:] - 5
    j = idx[:, None]
    who = w[:, None]
    ct = 5 + np.arange(5)
    dist = np.linalg.norm(x[j, who, :3] - x[:, 5:, :3], axis=2)
    reach = np.exp(-dist / 750)

    def extend(v):
        return np.broadcast_to(v[:, None], enemy.shape)

    state = np.stack(
        [
            np.ones_like(dist),
            np.log1p(dist / 400),
            reach,
            x[:, 5:, 5] / 100,
            x[:, 5:, 7] / 4500,
            extend(x[idx, w, 5] / 100),
            extend(x[idx, w, 7] / 4500),
            extend(other.sum(1) / 4),
            extend(enemy.sum(1) / 5),
            extend(np.exp(-(z["t"] - z["drop"]) / 320)),
        ],
        2,
    )

    def snapshot(h, wall=False):
        a = z["x"][:, h]
        vision = sight[:, h, :, :, int(wall)]
        align = links(a, vision, live & (a[:, :, 5] > 0))
        threat = align[j, ct, who]
        outgoing = align[j, who, ct]
        coverage = align[:, :5, 5:] * other[:, :, None]
        potential = np.exp(-np.linalg.norm(a[:, :5, None, :3] - a[:, None, 5:, :3], axis=3) / 750)
        nearby = potential * other[:, :, None] * (a[:, :5, 5] > 0)[:, :, None]
        direct = np.stack(
            [
                threat,
                outgoing,
                vision[j, ct, who],
                vision[j, who, ct],
                a[:, 5:, 14] > 0,
                extend(a[idx, w, 14] > 0),
                np.exp(-degrees(a)[j, ct, who] / 45),
            ],
            2,
        )
        cover = np.stack(
            [coverage.max(1), coverage.sum(1), nearby.max(1), (align[:, 5:, :5] * other[:, None]).max(2)], 2
        )
        return direct, cover

    direct, cover = snapshot(i)
    past, old = snapshot(i - 1 if i != 3 else 1)
    wall, dry = snapshot(i, True)

    def joined(v):
        return np.dstack([v, v[:, :, 0] * direct[:, :, 0], v[:, :, 2] * reach])

    base = np.dstack([state, direct])
    full = np.dstack([base, joined(cover)])
    swapped = cover[j, wrong]
    return dict(
        state=state,
        direct=base,
        full=full,
        wrong=np.dstack([base, joined(swapped)]),
        stale=np.dstack([base, joined(old)]),
        wall=np.dstack([state, wall, dry]),
        history=np.dstack([full, direct - past, cover - old]),
    )


def main():
    z, y, sight, d = load()
    fields = features(z, sight)
    live = z["x"][:, 3, 5:, 5] > 0
    targets = dict(
        hurt=(y["first"][:, None] == np.arange(5)) & y["hurt"][:, None],
        death=(y["gun"][:, None] == np.arange(5) + 5) & y["death"][:, None],
    )
    out = {}
    for split in SPLITS:
        for key, lab in targets.items():
            ok = ~y["tie"] if key == "hurt" else np.ones(len(live), bool)
            for name, x in fields.items():
                out[split + "_" + key + "_" + name] = fit(
                    x[ok],
                    live[ok],
                    lab[ok],
                    y[split + "_tr"][:, ok],
                    y[split + "_te"][:, ok],
                    penalty=6,
                    iterations=50,
                    limit=0.75,
                )
            print(split, key, torch.cuda.max_memory_allocated())
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
