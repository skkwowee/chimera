"""Teammate responses and trades after the first eligible shot."""

import numpy as np
import pandas as pd
from crocoiteeuclaseaixtapreplywin16 import OUT, compare, folds, grid, main


def outcomes(r, tick, u, v, bank, target):
    labels = []
    for rid, t, l, s in zip(r, tick, u, v, strict=True):
        lo, hi = np.searchsorted(bank[0], [rid, rid + 1])
        _, et, actor, victim, gun, kind, dmg = bank[:, lo:hi]
        mask = (et > t) & (et <= t + 128) & (gun == 1)
        hit = mask & (kind == 0) & (dmg > 0)
        kill = mask & (kind == 1)
        side = (actor >= 0) & (actor < 10) & (actor // 5 == l // 5)
        help_hit = hit & side & (actor != l) & (victim == s)
        retaliation = kill & side & (victim == s)
        first = kill & (actor == s) & (victim >= 0) & (victim < 10) & (victim // 5 == l // 5)
        lost = et[first].min(initial=t + 129)
        labels.append([help_hit.any(), retaliation.any(), (retaliation & (et > lost)).any()])
    return np.c_[labels, target[:, 2:]].astype(float)


def run(b, d, source, r, tick, u, v, frame, recent, clear, wall, view, bank, aim, target, history):
    j = np.arange(len(r))
    slots = np.arange(10)
    live = frame[:, :, 0] > 0
    ally = live & (slots // 5 == u[:, None] // 5) & (slots != u[:, None])
    wrong = v.copy()
    for step in range(4, 0, -1):
        alt = v // 5 * 5 + (v + step) % 5
        wrong = np.where(live[j, alt], alt, wrong)
    y = outcomes(r, tick, u, v, bank, target)

    def geometry(a):
        dist = np.linalg.norm(frame[:, :, 2:5] - frame[j, a, None, 2:5], axis=2)
        visible = clear[j[:, None], slots, a[:, None]] & ally
        focus = np.exp(-view[j[:, None], slots, a[:, None]] / 15) * ally
        back = np.exp(-view[j[:, None], a[:, None], slots] / 15) * ally
        near = np.exp(-dist / 800) * ally
        context = np.c_[near.max(1), visible.sum(1), (near * visible).max(1), (recent * ally).any(1)]
        angles = np.c_[
            focus.max(1), (focus * visible).max(1), (focus * recent).max(1), back.max(1), (back * visible).max(1)
        ]
        return context, angles

    context, angles = geometry(v)
    other, fake = geometry(wrong)
    designs = dict(
        allyonly=np.c_[aim, context, angles[:, :3]],
        shooteronly=np.c_[aim, context, angles[:, 3:]],
        base=aim,
        context=np.c_[aim, context],
        cover=np.c_[aim, context, angles],
        wrong=np.c_[aim, other, fake],
        wrongaim=np.c_[aim, context, fake],
    )
    groups = dict(
        all=j >= 0,
        blocked=~wall[j, u, v],
        choice=(wrong != v) & ally.any(1),
        quiet=~recent[j, u],
        unengaged=~(recent & ally).any(1),
    )
    print([(k, m.sum(), y[m].sum(0)) for k, m in groups.items()], flush=True)
    rows = []
    for k, tr, te in folds(b, source):
        assert not tr[te, j].any()
        weights = tr / np.bincount(r)[r]
        losses = {}
        for name, x in designs.items():
            pen = np.full((len(tr), x.shape[1] + 1), 10.0)
            pen[:, :8] = 2
            p = np.stack([grid(x, label * 0.998 + 0.001, weights, pen)[te, j] for label in y.T], 1)
            losses[name] = (p - y) ** 2
        pairs = [("cover", name) for name in ["base", "context", "wrong", "wrongaim", "allyonly", "shooteronly"]] + [
            ("context", "base")
        ]
        for scope, m in groups.items():
            compare(rows, d, r, m, 32, scope, k[:-1], losses, pairs, ["help", "kill", "trade", "death", "win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseaixtaptrade.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main(run)
