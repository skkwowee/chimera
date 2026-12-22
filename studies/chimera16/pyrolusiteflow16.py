"""Pyrolusite. How much of the last forecast is still plausible?

At preplant wound +2s find the latest earlier such reading 1-5s ago.
The time since then and the confirmed losses determine the likelihood
of each old five-second count scenario. In the main test each loss is
uniformly timed conditional on final counts. Reweight the earlier
probabilities, price the posterior scenarios at their original values,
then transfer one quarter of the gap to the current forecast in log
odds. Adjust only Tantalite's casualty component. Retain Columbite
Half's history and equipment corrections. Compare with Half's original
momentum rule on eligible development readings. Actual timing need
not be uniform. The original and refreshed five-second windows end at
different times. Short rounds are retained.

Controls use faster or slower attrition, ignore losses, condition only
on possibility, change the clock or reverse the adjustment. Additional
tests retain the momentum term only when a player died. No knowledge
of a future wound or the next plant. Spectator only.
"""

import numpy as np
import pandas as pd
from columbitevalue16 import (
    OUT,
    SET,
    assess,
    designs,
    development,
    fit,
    gather,
    groups,
    labels,
    ledger,
    logit,
    momentum,
    perturb,
    roster,
    sample,
)
from phosgenitevalue16 import side
from scipy.special import comb, expit
from tantaliteprice16 import FILE as PRICE

FILE = OUT / "pyrolusiteflow-round-local.npz"


def odds(p):
    return logit(p.clip(1.0e-5, 1 - 1.0e-5))


def former(z, delay=64):
    t = z["r"].astype(np.int64) * 10**7 + z["tick"]
    assert (np.diff(t) > 0).all()
    old = np.maximum(0, np.searchsorted(t, t - delay, side="right") - 1)
    dt = t - t[old]
    ok = (z["r"] == z["r"][old]) & (dt <= 320) & (dt >= delay)
    old = np.where(ok, old, np.arange(len(t)))
    lost = side(z["live"][old]) - side(z["live"])
    assert (lost >= 0).all()
    return old, ok, lost


def update(z, f, rates, delay=64):
    old, ok, lost = former(z, delay)
    dt = (z["tick"] - z["tick"][old]) / 320
    grid = np.arange(36)
    due = np.stack([grid // 6, grid % 6], 1)
    extra = due[None] - lost[:, None]
    possible = (extra >= 0).all(2)
    combinations = comb(due[None], lost[:, None]).prod(2)
    current = odds(f[:, 71])
    prior = odds(f[old, 71])
    price = expit(rates[old])
    base = odds((f[old, :36] * price).sum(1))
    delta = {"ignore": (prior - current).clip(-1, 1) * ok}
    for k, fraction in [("uniform", dt), ("fast", np.sqrt(dt)), ("slow", dt**2), ("possible", None)]:
        # The factor for elapsed losses cancels between scenarios.
        weight = possible if fraction is None else combinations * (1 - fraction[:, None]) ** extra.clip(0).sum(2)
        law = weight * f[old, :36]
        mass = law.sum(1)
        post = odds((law * price).sum(1) / mass.clip(1.0e-9))
        delta[k] = (prior + post - base - current).clip(-1, 1) * ok * (mass > 1.0e-7)
    return delta


def main():
    z = sample()
    d = development()[0]
    frame = d.iloc[z["r"]].reset_index(drop=True)
    order = roster()
    idx, _ = labels(z)
    x, count, forms, _ = designs(z, d)
    rows = []
    save = {k: z[k] for k in ("tick", "r")}
    old, ok, lost = former(z)
    changed = lost.sum(1) > 0
    for s, cv in groups(d, dict(r=z["r"], frame=frame)):
        f = gather(SET, z, s)["joint"]
        h = gather(OUT / "columbiteform-history-local.npz", z, s)
        prev, _, _ = ledger(z, frame, f, idx, order)
        pred, _ = fit(z, x, count, {k: forms[k] for k in ("count", "combined")}, idx, f, cv)
        p = f[:, 71]
        step = momentum(z, f, 64)
        gear = 0.5 * (logit(pred["combined"].clip(1.0e-6, 1 - 1.0e-6)) - logit(pred["count"].clip(1.0e-6, 1 - 1.0e-6)))
        damage = logit(h["surviving"]) - logit(p)
        prior = 4 * prev[:, 7]
        state = perturb(p, gear + 0.5 * (damage + prior))
        base = perturb(state, step)
        rates = gather(PRICE, z, s)["count"]
        moves = update(z, f, rates)
        v = moves["uniform"]
        values = {k: perturb(state, 0.25 * a) for k, a in moves.items()}
        values.update(
            half=base,
            joint=p,
            no_update=state,
            reverse=perturb(state, -0.25 * v),
            double=perturb(state, 0.5 * v),
            mix=perturb(state, 0.125 * v + 0.5 * step),
            keep=perturb(state, np.where(changed, step, 0.25 * v)),
            quiet=perturb(state, np.where(changed, 0.25 * v, step)),
            shorter=perturb(state, 0.25 * update(z, f, rates, 24)["uniform"]),
            longer=perturb(state, 0.25 * update(z, f, rates, 128)["uniform"]),
        )
        for tag, mask in [("recent", ok), ("changed", ok & changed), ("same", ok & ~changed), ("all", ok | ~ok)]:
            assess(
                rows,
                dict(r=z["r"][mask]),
                frame.iloc[mask],
                s,
                tag,
                z["win"][mask],
                {k: v[mask] for k, v in values.items()},
                ["uniform", "mix"],
            )
        if s == "strict":
            with np.load(OUT / "columbiteblend-win-local.npz") as b:
                np.testing.assert_allclose(base, b["half"], atol=1.0e-6)
        save.update({s + "_" + k: values[k] for k in ("half", "uniform", "mix")})
        print(s, {k: round(((a[ok] - z["win"][ok]) ** 2).mean(), 7) for k, a in values.items()}, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "pyrolusiteflow.csv", index=False, float_format="%.9f")
    np.savez_compressed(FILE, **save)


if __name__ == "__main__":
    main()
