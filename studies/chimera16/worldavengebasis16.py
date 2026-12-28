"""Separate team totals and differences with independent penalties on state and tactics. Development only."""

from functools import partial

import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from worldavengeadvance16 import OUT, compare, run, study


def state_design(ctx, side, use):
    n0, n1, h0, h1, hp = ctx[:, -5:].T
    assert ctx.shape[1] == 24
    np.testing.assert_allclose(ctx[use, 3] + ctx[use, 4], (n0 + n1)[use] + 1)
    np.testing.assert_allclose(ctx[use, 3] - ctx[use, 4], (n0 - n1 - side)[use])
    own = np.where(side > 0, n0, n1)
    opp = np.where(side > 0, n1, n0)
    extra = (
        side[:, None] * np.c_[hp - 0.5, (own - opp) / 3, (own + opp - 5) / 4, own == 1, opp == 1, (h0 - h1) * side / 3]
    )
    previous = np.c_[ctx, extra]
    # Initial counts follow from current counts plus the known victim side.
    keep = np.delete(ctx[:, :-5], [3, 4], axis=1)
    basic = np.c_[n0 - n1, n0 + n1, h0 - h1, h0 + h1]
    state = np.c_[keep, hp, extra[:, [0, 2, 3, 4]], basic]
    raw = np.c_[keep, hp, extra[:, [0, 2, 3, 4]], n0, n1, h0, h1]
    assert np.linalg.matrix_rank(state[use]) == np.linalg.matrix_rank(previous[use])
    return state, raw, previous


def basis(rows, split, meta, g, use, k, sw, truth, down, ctx, side, pool, full, risk, value, y, values, f):
    state, raw, previous = state_design(ctx, side, use)
    danger = side[:, None] * np.column_stack([pool(f[:, i]) for i in [4, 5, 6, 9, 10]])
    event = pool(truth)
    mass = pool(full)
    joint = pool(full * risk)

    def loss(p):
        assert ((p >= 0) & (p <= 1)).all()
        return ((p - y) ** 2)[:, None]

    def direct(mat, pen):
        return loss(expit((mat * value(mat, pen=pen)).sum(1)))

    def forecast(mat, pen, tactical, probability=mass):
        design = np.c_[mat, side * event, side * down]
        co = value(design, pen=torch.cat([pen, pen.new_full((2,), tactical)]))
        raw = (mat * co[:, :-2]).sum(1)
        quiet = expit(raw)
        traded = expit(raw + side * co[:, -2])
        after = expit(raw + side * co[:, -2:].sum(1))
        return loss(quiet + probability * (traded - quiet) + joint * (after - traded))

    def penalties(n):
        return torch.full((n,), 30.0, device="cuda", dtype=torch.float64)

    np.testing.assert_allclose(forecast(ctx, penalties(ctx.shape[1]), 30), values["fresh"], atol=1e-8)
    scores = {"original": values["direct"], "duplicate": direct(previous, 30), "raw": direct(raw, 30)}
    tests = [("duplicate", "original"), ("raw", "duplicate")]
    for strength in [3, 10, 30, 90]:
        pen = penalties(state.shape[1])
        pen[-4:] = strength
        key = f"s{strength}"
        scores[key] = direct(state, pen)
        tests.extend([(key, "duplicate"), (key, "raw")])
        if strength != 30:
            tests.append((key, "s30"))
        for tactical in [10, 30, 90]:
            prefix = f"{key}t{tactical}"
            shared = np.c_[state, danger]
            both = torch.cat([pen, pen.new_full((danger.shape[1],), tactical)])
            scores[prefix + "Path"] = forecast(state, pen, tactical)
            scores[prefix + "Aim"] = direct(shared, both)
            scores[prefix + "Both"] = forecast(shared, both, tactical)
            tests.extend([(prefix + "Path", key), (prefix + "Aim", key), (prefix + "Both", prefix + "Aim")])
    compare(rows, meta, g, use, 16, "basis", split, scores, tests, ["winner"])
    print(split, "basis", flush=True)


if __name__ == "__main__":
    rows = []
    run(partial(study, cache={}, rows=rows, calls=[], extension=basis), motion=True)
    pd.DataFrame(rows).to_csv(OUT / "worldavengebasis16_scores.csv", index=False, float_format="%.10f")
