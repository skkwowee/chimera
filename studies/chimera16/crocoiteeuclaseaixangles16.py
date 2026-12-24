"""Does teammate coverage of the same incoming threats predict survival? Development only."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixcross16 import OUT, compare, fit, folds, main, prepare, store


def audit(b, d, src, n, a, i, j, live, motion, pooled):
    r, t, g, valid, targets, baseline, earliest, index = prepare(b, d, src, n, a, i, j, live, motion, pooled)
    h = np.arange(len(i))
    slots = np.arange(10)
    ally = live & ~valid & (slots != j[:, None])
    with np.load(store("ray")) as ray:
        clear = ray["wall0"][i] & ~ray["smoke0"][i]
        focus = np.exp(-ray["angle0"][i] / 10)
        awake = 1 - ray["flash0"][i].clip(0, 1)
        past = ray["wall16"][i] & ~ray["smoke16"][i]
    pos = a["pose"][i, :, :, 2:5]
    delta = pos[:, -1] - pos[h, -1, j, None]
    distance = np.linalg.norm(delta, axis=2)
    direction = delta / distance[:, :, None].clip(1)
    incoming = valid & clear[h, :, j]
    near = np.exp(-distance / 800)
    aim = focus[h, :, j] * awake
    danger = incoming * near * aim
    angle = (1 - direction @ direction.transpose(0, 2, 1)).clip(0, 2) / 2
    spread = (angle * incoming[:, :, None] * incoming[:, None, :]).max((1, 2))
    wide = (angle[h, g] * incoming).max(1)
    support = (ally[:, :, None] * clear * focus * awake[:, :, None]).max(1)
    old = (ally[:, :, None] * past * focus * awake[:, :, None]).max(1)
    # Rotate which opponent is covered, keeping the team's distribution unchanged.
    order = np.argsort(~valid, axis=1, kind="stable")
    rank = np.argsort(order, axis=1)
    alt = order[h[:, None], (rank + 1) % valid.sum(1)[:, None]]

    def features(s):
        return np.c_[
            (s * incoming).max(1), (danger * (1 - s)).max(1), s[h, g], (s * valid * (slots != g[:, None])).max(1)
        ]

    count = np.c_[baseline["adjusted"], incoming.sum(1), ally.sum(1), danger.max(1)]
    angles = np.c_[count, spread, wide]
    velocity = pos[:, -1] - pos[:, -3]
    closing = ((velocity[h, j, None] - velocity) * direction).sum(2).clip(-100, 100) / 100
    moving = np.c_[angles, (incoming * closing).sum(1), (valid * closing).max(1)]
    designs = dict(
        base=baseline["adjusted"],
        count=count,
        angles=angles,
        moving=moving,
        cover=np.c_[moving, features(support)],
        wrong=np.c_[moving, features(support[h[:, None], alt])],
        old=np.c_[moving, features(old)],
    )
    print(
        "incoming 1+,2+, wide, supported",
        incoming.any(1).sum(),
        sum(incoming.sum(1) > 1),
        sum(spread > 0.25),
        sum((incoming * support).max(1) > 0.1),
    )
    targets = {k: targets[k] for k in ("other", "death", "trade")}
    rows = []
    for key, tr, te in folds(b, np.array([index[rid] for rid in r])):
        assert not tr[te, h].any()
        w = tr.astype("f") / np.bincount(r)[r].astype("f")
        vals = {tag: np.stack([(fit(x, y, w, te) - y) ** 2 for y in targets.values()], 1) for tag, x in designs.items()}
        for scope, take in dict(all=i >= 0, first=t == earliest[r], multiple=valid.sum(1) > 1).items():
            compare(
                rows,
                d,
                r,
                take,
                0,
                scope,
                key[:-1],
                vals,
                [
                    ("count", "base"),
                    ("angles", "count"),
                    ("moving", "angles"),
                    ("cover", "moving"),
                    ("cover", "wrong"),
                    ("cover", "old"),
                    ("cover", "base"),
                ],
                list(targets),
            )
        print(key, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixangles.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(audit)
