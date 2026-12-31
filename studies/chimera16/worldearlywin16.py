"""Nested development winner test of predicted fresh engagements at the kill tick."""

from functools import partial

import numpy as np
import pandas as pd
from worldcasualtycost16 import design, report
from worldearlygate16 import OUT, fit, joint, openings, study


def test(d, now, k, age, r, a, b, bank, z, opened, y):
    d = d.rename(columns={"trigger_row": "kill_row", "trigger_tick": "kill_tick"})
    live = now[:, :, 5] > 0
    enemy = live & (np.arange(10) // 5 != k[:, None] // 5)
    mask = enemy.any(1)
    assert mask[r].all()
    r = np.cumsum(mask)[r] - 1
    d = d.loc[mask].reset_index(drop=True)
    now, k, age, live, enemy = (x[mask] for x in (now, k, age, live, enemy))
    ally = live & ~enemy
    n = len(d)
    win = (d.win.to_numpy() == (k >= 5)).astype(float)
    cz, u, i, death = design(d, now, k, age, live, enemy, offset=0)
    values = now[:, :, 5:8] / [100, 100, 5000]
    balance = enemy.sum(1) - ally.sum(1)
    state = [k >= 5, age / 6400, balance == -1, balance == 0, balance > 0]
    for side in (enemy, ally):
        state.extend(
            [side.sum(1)]
            + [(side * now[:, :, j]).sum(1) / scale for j, scale in [(5, 100), (6, 100), (7, 5000), (14, 3)]]
        )
        sel = side[u, i]
        pool = np.zeros((n, 10))
        np.maximum.at(pool, u[sel], cz[sel, 11:])
        state.append(pool)
    raw = np.column_stack(state)
    ids = np.unique(d.series.to_numpy(), return_inverse=True)[1]
    sample = np.random.default_rng(16).integers(ids.max() + 1, size=(3000, ids.max() + 1))
    rounds = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    weight = 1 / np.bincount(rounds)[rounds]
    names = d.pair.str.split("|", regex=False)
    rows = []
    for split, fold in [
        ("series", ids % 5),
        ("maps", np.unique(d["map"].to_numpy(), return_inverse=True)[1]),
        ("teams", np.unique(d.pair.to_numpy(), return_inverse=True)[1]),
    ]:
        pred = {}
        held = np.full((n, 11), np.nan)
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(ids, ids[te])
            if split == "teams":
                tr &= names.map(set(names[te].explode()).isdisjoint).to_numpy()
            nested = [(tr, ~tr)] + [(tr & (ids % 3 != j), tr & (ids % 3 == j)) for j in range(3)]
            assert all(t.any() and v.any() and not np.intersect1d(ids[t], ids[v]).size for t, v in nested)
            p = joint(cz, u, i, death, nested)
            held[te] = p[te]
            core = [raw]
            for side in (enemy, ally):
                q = p[:, :10] * side
                core.extend([q.sum(1), (q[:, :, None] * values).sum(1)])
            base = np.column_stack(core)
            pair_masks = [(t[r], v[r]) for t, v in nested]
            direction = joint(
                z,
                np.repeat(np.arange(len(r)), 2),
                np.tile([0, 1], len(r)),
                y,
                [(t & opened, v) for t, v in pair_masks],
                slots=2,
            )[:, :2]
            designs = dict(state=raw, casualty=base)
            for mode in ["motion", "reverse", "peer", "corner"]:
                po = fit(bank[mode], opened, None, ids[r], masks=pair_masks)
                hit = po[:, None] * direction
                incoming = np.zeros((n, 10))
                peak = np.zeros_like(incoming)
                for j, victim in enumerate((b, a)):
                    np.add.at(incoming, (r, victim), hit[:, j])
                    np.maximum.at(peak, (r, victim), hit[:, j])
                total, hp, support = [
                    np.column_stack([(mass * side).sum(1) for side in (enemy, ally)])
                    for mass in (incoming, incoming * values[:, :, 0], incoming - peak)
                ]
                if mode == "motion":
                    designs["total"] = np.c_[base, total]
                    designs["hp"] = np.c_[base, total, hp]
                designs[mode] = np.c_[base, total, hp, support]
            for name, m in designs.items():
                pred.setdefault(name, np.full(n, np.nan))[te] = fit(
                    np.c_[np.ones(n), m], win, None, ids, masks=[(tr, te)], sample_weight=weight
                )[te]
        assert np.isfinite(held).all() and all(np.isfinite(v).all() for v in pred.values())
        pairs = [
            ("state", "state"),
            ("casualty", "state"),
            ("total", "casualty"),
            ("hp", "total"),
            ("motion", "hp"),
            ("motion", "casualty"),
            ("motion", "reverse"),
            ("motion", "peer"),
            ("motion", "corner"),
            ("reverse", "casualty"),
            ("peer", "casualty"),
            ("corner", "casualty"),
        ]
        report(balance, n, weight, ids, sample, rounds, win, pred, pairs, split, rows, death, held)
    pd.DataFrame(rows).to_csv(OUT / "worldearlywin16_scores.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    openings(extension=partial(study, extension=test))
