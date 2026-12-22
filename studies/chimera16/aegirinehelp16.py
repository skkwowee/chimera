"""Aegirine. Who reaches a threat before the player takes damage?

Compare direct outcomes with a product of held five-bin forecasts.
Split equal bins evenly. Labels split only equal ticks. Helper
means a different ally damages the threat first. Edge requires
an unflashed threat facing within 45 degrees with a clear probe
and loaded gun ready in eight ticks. Gap adds the player's lack
of such weapon readiness. Mask other slots for subset scores.
Development spectator analysis only.
"""

import numpy as np
import pandas as pd
from aegirineorder16 import FILE, MAIN, TEST, bank, choose, development, goal, loadkit, read
from aegirinerace16 import FILE as RACE
from aegirinescore16 import OUT, assess_one, exposure, models
from ferberiteduel16 import local


def combine(a, j, ok):
    b = a[np.arange(len(j))[:, None], j]

    def earlier(x, y):
        mass = y.sum(2)
        remain = 1 - mass.cumsum(2) + mass * 0.5
        return (x * remain[:, :, None, :]).sum(3)

    none = (1 - a.sum((2, 3))) * (1 - b.sum((2, 3)))
    p = np.concatenate([earlier(a, b), earlier(b, a), none[..., None]], 2) * ok[..., None]
    np.testing.assert_allclose(p.sum(2), ok, atol=1e-6)
    return p


def summary(q, j):
    self_ = np.eye(5)[np.arange(10) % 5]
    helper = q[:, :, 5:10] * (1 - self_)
    return dict(
        full=q,
        risk=q[:, :, :5].sum(2),
        threat=(q[:, :, :5] * np.eye(5)[j % 5]).sum(2),
        self=(q[:, :, 5:10] * self_).sum(2),
        helper=helper.sum(2),
        specific=helper,
    )


def problem(z, m):
    b = bank(z)
    kit = loadkit(z)
    j, match = choose(z, b, kit)
    y, _, time = goal(z, j, match)
    risk, gap, backup = exposure(z, b, kit)
    j = j[m]
    row = np.arange(len(j))[:, None]

    def picked(x):
        return x[m][row, np.arange(10), j % 5]

    live = match[m].sum(2) > 0
    edge = picked(risk)
    assert (edge == risk[m].any(2)).all()
    masks = dict(
        all=live, edge=edge, gap=picked(gap), killer=local(z)[m] == z["killer"][m, None], backup=picked(backup)
    )
    return j, y[m], time[m], masks


def main():
    z = read()
    m = z["dt"] == 16
    fr = development()[0].iloc[z["r"][m]].reset_index(drop=True)
    here = dict(r=z["r"][m])
    j, y, _, masks = problem(z, m)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["threat"], j)
    actual = summary(y, j)
    print({k: (v.sum(), round(float((actual["helper"] * v).sum()), 2)) for k, v in masks.items()}, flush=True)
    rows = []
    for s in ("strict", "teams", "maps"):
        raw = {k: v.astype(float) for k, v in models(FILE, z, m, s).items()}
        assert set(raw) == set(MAIN + (TEST if s == "strict" else ()))
        t = models(RACE, z, m, s)
        for key in ("race", "separate"):
            raw[key] = combine(t["time_" + key].astype(float), j, masks["all"])
        pred = {k: summary(v, j) for k, v in raw.items()}
        for tag, h in masks.items():
            for task, a in actual.items():
                if tag != "all" and task not in ("helper", "specific", "risk", "self"):
                    continue
                mask = h[..., None] if a.ndim == 3 else h
                assess_one(
                    rows,
                    here,
                    fr,
                    s,
                    np.ones(m.sum(), bool),
                    tag,
                    task,
                    a * mask,
                    {k: v[task] * mask for k, v in pred.items()},
                    "pair",
                )
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "aegirinehelp.csv", index=False, float_format="%.9f")


if __name__ == "__main__":
    main()
