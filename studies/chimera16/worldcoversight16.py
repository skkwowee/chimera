"""Refresh optical access at +16 ticks independently of aim. Development only."""

from functools import partial

import numpy as np
import pandas as pd
from scipy.special import expit
from worldbroad16 import OUT, compare, core, fit
from worldcoverdamage16 import run, study
from worldreplysight16 import contacts


def refresh(row, p, q, tick, future, alive, offset=16):
    gap = future[row, q, :3] - future[row, p, :3]
    gap[:, 2] -= 19
    yaw, pitch = np.deg2rad(future[row, p, 3:5]).T
    view = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
    deg = np.rad2deg(np.arccos(((gap * view).sum(1) / np.linalg.norm(gap, axis=1).clip(1)).clip(-1, 1)))
    update = np.zeros((len(row), 14))
    update[:, 0] = np.exp(-deg / 15)
    now = tick + offset
    data = contacts(row, p, q, now, now - core()["tick"], future, alive, {"update": update})
    index = np.full((len(tick), 10, 10), -1)
    index[row, p, q] = np.arange(len(row))
    return data, index


def evaluate(
    rows,
    split,
    meta,
    g,
    mask,
    w,
    fold,
    row,
    p,
    q,
    tick,
    future,
    alive,
    r,
    a,
    b,
    train,
    valid,
    weights,
    n,
    total,
    hit,
    dt,
    stale,
    fresh,
    wrong,
    cache,
    calls,
):
    if not cache:
        cache["read"] = refresh(row, p, q, tick, future, alive)
    data, index = cache["read"]
    ids = index[r, a, b]
    assert (ids >= 0).all()
    dry, sight, flash = [data[name][ids] for name in ("dry", "sight", "flash")]
    assert (flash[:, 0] <= sight[:, 0]).all() and (sight[:, 0] <= dry[:, 0]).all()
    np.testing.assert_allclose(flash[:, 1], flash[:, 0] * fresh[:, 1])
    losses = {}
    use = mask & (n > 0)
    seq = np.flatnonzero(valid & mask[r])

    def model(name, mat):
        co = fit(mat[train], hit[train], np.arange(len(train)), weights, True, pen=30)
        prob = expit((mat * co[fold[r]]).sum(1))
        losses[name] = (total(valid * (prob - hit) ** 2) / n.clip(1))[:, None]
        # Highest probability per clock, then first threshold crossing per round.
        order = seq[np.lexsort((-prob[seq], tick[r[seq]]))]
        peak = pd.Series(prob[order]).groupby(g[r[order]]).max().sort_values(ascending=False).to_numpy()
        budget = round(0.1 * len(peak))
        sel = order[prob[order] >= peak[budget - 1]]
        _, i = np.unique(g[r[sel]], return_index=True)
        take = sel[i]
        assert len(take) == budget
        ok = take[hit[take]]
        calls.append(
            dict(
                split=split,
                model=name,
                rounds=len(peak),
                calls=len(take),
                hits=len(ok),
                errors=len(take) - len(ok),
                expected=prob[take].sum(),
                quarter=(dt[ok] >= 16).sum(),
                median_s=np.median(dt[ok]) / 64 if len(ok) else np.nan,
            )
        )

    model("stale", stale)
    model("fresh", np.c_[stale, fresh])
    model("line", np.c_[stale, flash[:, 0]])
    for name, z in [("dry", dry), ("smoke", sight), ("flash", flash)]:
        model(name, np.c_[stale, fresh, z[:, :2]])
    model("wrong", np.c_[stale, wrong, flash[:, 0], flash[:, 0] * wrong[:, 1]])
    model("mutual", np.c_[stale, fresh, flash])
    tests = [
        ("fresh", "stale"),
        ("line", "stale"),
        ("dry", "fresh"),
        ("smoke", "dry"),
        ("flash", "smoke"),
        ("flash", "fresh"),
        ("flash", "line"),
        ("flash", "wrong"),
        ("mutual", "flash"),
    ]
    compare(rows, meta, g, use, 16, "damage", split, losses, tests, ["hit"])
    print(split, "access", [(z[seq, 0].sum(), (z[seq, 0] * hit[seq]).sum()) for z in (dry, sight, flash)], flush=True)


if __name__ == "__main__":
    calls = []
    run(partial(study, checks=([], []), extension=partial(evaluate, cache={}, calls=calls)), "worldcoversight16")
    pd.DataFrame(calls).to_csv(OUT / "worldcoversight16_calls.csv", index=False, float_format="%.10f")
