"""Braunite. Can quiet presence complement prior exchange history?

Integrate the site adjustment from Pyrolusite with the historical
increments in Columbite Sum in log odds. Primary Full against Sum.
Halfway between the two history weights, exposure, strength and
opposite-site controls, and testing equal round weights are secondary.
Use available prefix information only. No inference of intent or
awareness. Short readings overlap. Reused development folds only.
"""

import numpy as np
import pandas as pd
from aragonitebank16 import window
from braunitestage16 import CACHE
from columbitevalue16 import (
    OUT,
    SET,
    assess,
    development,
    gather,
    labels,
    ledger,
    logit,
    perturb,
    roster,
    rotate,
    sample,
)
from phosgenitevalue16 import SIGN, cues, force, gap, side
from pyrolusiteflow16 import FILE as FLOW
from scipy.special import expit
from tidetail16 import intervals

FILE = CACHE / "braunitebridge-prices-local.npz"


def reserves(z):
    body, danger = force(z, cues(z), "full")
    now = z["dist"][:, 0]
    p = expit(2 * gap((np.exp(-now[:, :, :5] / 825) * (body + 2 * z["kit"][:, :, 0])[:, None, :5]).sum(2)))
    dist = p[:, None] * now[:, 0] + (1 - p[:, None]) * now[:, 1]
    other = (1 - p[:, None]) * now[:, 0] + p[:, None] * now[:, 1]
    with np.load(OUT / "popfire-local.npz") as cache:
        row, e = window(cache["events"], z["r"], z["tick"] - 192, 192)
    assert ((z["tick"][row] - e[:, 1] >= 0) & (z["tick"][row] - e[:, 1] < 192)).all()
    fired = np.zeros_like(z["live"])
    use = (e[:, 2] >= 0) & (e[:, 4] == 1) & (e[:, 5] == 2)
    fired[row[use], e[use, 2]] = True
    opened = z["seen"].any((1, 2))
    quiet = z["live"] & ~opened & ~fired
    side_weight = 0.2 * abs(2 * p[:, None] - 1) * SIGN[None]
    reach = side_weight * np.exp(-dist / 1400) * z["live"]
    key = reach * quiet
    signals = dict(
        focus=key,
        all_live=reach,
        unfired=reach * ~fired,
        blocked=reach * ~opened,
        spent=reach * ~quiet,
        strength=key * body,
        lowrisk=key * (1 - danger),
        other=side_weight * np.exp(-other / 1400) * quiet,
        rotated=reach * np.take_along_axis(quiet, rotate(z["live"]), axis=1),
    )
    return signals, quiet, dist, p


def histories(z, frame, s, idx, order):
    f = gather(SET, z, s)["joint"]
    h = gather(OUT / "columbiteform-history-local.npz", z, s)
    prev, _, _ = ledger(z, frame, f, idx, order)
    damage = logit(h["surviving"]) - logit(f[:, 71])
    results = 4 * prev[:, 7]
    half = gather(FLOW, z, s)["half"]
    return f, half, damage, results


def equal(rows, z, frame, s, pred, model):
    _, r, n = np.unique(z["r"], return_inverse=True, return_counts=True)
    w = 1 / n[r]
    loss = np.column_stack([(v - z["win"]) ** 2 for v in pred.values()])
    cost = np.average(loss, axis=0, weights=w)
    j = list(pred).index(model)
    conf = intervals(frame, w, loss - loss[:, j, None])
    for i, k in enumerate(pred):
        if j != i:
            rows.append(
                dict(
                    split=s,
                    scope="equal",
                    task="win",
                    n=len(n),
                    model=model,
                    ref=k,
                    score=cost[j],
                    base=cost[i],
                    gain=cost[i] - cost[j],
                    **{a: v[i] for a, v in conf.items()},
                )
            )


def main():
    z = sample()
    frame = development()[0].iloc[z["r"]].reset_index(drop=True)
    idx, _ = labels(z)
    order = roster()
    signals, quiet, dist, p = reserves(z)
    delta = signals["focus"].sum(1)
    rows = []
    save = {k: z[k] for k in ("tick", "r")}
    for s in ("strict", "teams", "maps"):
        f, half, dmg, res = histories(z, frame, s, idx, order)
        extra = 0.5 * (dmg + res)
        full = perturb(half, extra)
        pred = dict(
            half=half,
            joint=f[:, 71],
            focus=perturb(half, delta),
            sum=full,
            full=perturb(full, delta),
            middle=perturb(half, delta + 0.5 * extra),
            history_only=perturb(half, delta + 0.5 * res),
            damage_only=perturb(half, delta + 0.5 * dmg),
            no_history=perturb(half, delta - extra),
            opposite=perturb(full, -delta),
            mild=perturb(full, 0.5 * delta),
            doubled=perturb(full, 2 * delta),
        )
        pred.update({k: perturb(full, a.sum(1)) for k, a in signals.items() if k != "focus"})
        if s == "strict":
            for k, b in (("focus", 0.1284058068), ("sum", 0.1284963793)):
                np.testing.assert_allclose(((pred[k] - z["win"]) ** 2).mean(), b, atol=1.0e-8)
        assess(rows, z, frame, s, "win", z["win"], pred, ["full", "middle"])
        equal(rows, z, frame, s, pred, "full")
        for tag, mask in [
            ("no_line", ~z["seen"].any((1, 2, 3))),
            ("even", gap(side(z["live"])) == 0),
            ("local", ((dist <= 800) & quiet).any(1)),
            ("clear", np.abs(2 * p - 1) > 0.65),
            ("aligned", delta * extra > 0),
            ("divided", delta * extra < 0),
        ]:
            assess(
                rows,
                dict(r=z["r"][mask]),
                frame.iloc[mask],
                s,
                tag,
                z["win"][mask],
                {k: pred[k][mask] for k in ("full", "sum", "focus", "half", "all_live", "rotated", "middle")},
                ["full"],
            )
        save.update({s + "_" + k: pred[k] for k in ("half", "full", "sum", "focus", "middle", "all_live")})
        print(s, {k: round(((v - z["win"]) ** 2).mean(), 7) for k, v in pred.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "braunitebridge.csv", index=False, float_format="%.10f")
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()
