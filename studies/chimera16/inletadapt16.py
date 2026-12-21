"""Does an earlier first-hit advantage predict this round?

Maintain a running surprise total by side and player against the two
freeze-end buys. All signed histories are shrunk with 20 neutral rounds.
Within each refit a small regression predicts excess round success from
the prior histories using training rounds only. Four disjoint blocks
of training series supply the inputs for that second regression. Apply
a fixed conversion from win probability near 0.5 to log odds and add to
the held passage forecast. No updating from any current-round result.

Single metrics test a fixed positive shift per unit of residual, before
any learning. The first-hit model also tests using only survivors, cycling
all five assignments (including dead), or splicing into the conditional
direction forecast for a pair while preserving matchup probability. Win
weighting is equal series then rounds then pauses. Duel rows are conditional
on observing a first opposing firearm death through five seconds. These
are development comparisons, including the choice to examine initiative.
"""

import argparse

import numpy as np
import pandas as pd
from commitjoint16 import data
from commitstrict16 import compare
from covejoint16 import get
from edgepick16 import sides
from firstrike16 import I, J
from history16 import OUT, development, load_forecasts
from inletprior16 import NAMES, adjusted, read
from leanclock16 import weights
from reefform16 import price
from scipy.special import expit, logit
from strandfit16 import SPLITS
from volleyfirst16 import folds
from volleygrid16 import read as gun


def path(s):
    return OUT / f"inletadapt-{s}-local.npz"


def team(x):
    t, ct = np.moveaxis(x.reshape(len(x), 2, 5, -1).mean(2), 1, 0)
    return t - ct


def rule(x):
    return team(x)[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 12, 13, 14, 15]]


def fit(d, z, groups, use):
    inner = pd.factorize(d.series.iloc[z["r"]], sort=True)[0] % 4
    y = z["y"]
    offset = 20 + z["n"][:, None, None]

    def basis(a):
        expected, prev = adjusted(z, a)
        return prev / offset, (y - expected)[:, :5, 0].mean(1)

    final = np.full_like(y, np.nan)
    bank = {k: np.full(len(y), np.nan) for k in ["learn", "buy", "fight", "response", "raw", "full"]}
    for a, b in groups:
        assert not (a & b).any()
        value, _ = basis(a)
        target = np.empty(len(y))
        x = np.zeros_like(y)
        for j in range(4):
            tr = a & (inner != j)
            te = a & (inner == j)
            if not te.any():
                continue
            if not tr.any():
                raise ValueError("empty inner split")
            work, goal = basis(tr)
            x[te] = work[te]
            target[te] = goal[te]
        final[b] = value[b]
        x[b] = value[b]
        mat = rule(x)
        raw = rule(z["ay"] / offset)
        # Regularize all slopes on the probability rather than logit scale.
        for name, features in dict(
            learn=mat[:, :4], buy=mat[:, :1], fight=mat[:, 1:8], response=mat[:, 10:], raw=raw[:, :4], full=mat
        ).items():
            u = features[a]
            beta = np.linalg.solve(u.T @ u + np.eye(u.shape[1]) * 18, u.T @ target[a])
            bank[name][b] = 4 * features[b] @ beta
    assert np.isfinite(final[use]).all()
    return final, {k: v[use] for k, v in bank.items()}


def build(s):
    d = development()[0]
    z = read()
    g = data()[0]
    n = len(load_forecasts()[0])
    use, groups = folds(d, z["r"], n, s)
    values, learn = fit(d, z, groups, use)
    demo = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    rd = np.searchsorted(z["r"], g["r"], side="right") - 1
    np.testing.assert_array_equal(demo[z["r"][rd]], demo[g["r"]])
    ix = use[rd]
    r = g["r"][ix]
    x = values[rd[ix]]
    prior = team(x)
    win = get("passagevalue", s, r, "full")
    first = get("reticledir", s, r, "support")
    given = price(s, r, first)
    np.testing.assert_allclose(win, (first * given).sum(1), atol=1e-6)
    out = dict(base=win, previous=get("reefform", s, r, "wins_live"))
    offsets = {k: v[np.searchsorted(z["r"][use], r, side="right") - 1] for k, v in learn.items()}
    for j in [0, 1, 2, 3, 4, 5, 6, 7, 9]:
        offsets[NAMES[j]] = prior[:, j]
    offsets["rawfirst"] = team(z["ay"][rd[ix]] / (20 + z["n"][rd[ix], None, None]))[:, 3]
    a, b = sides(first[:, :50])
    mass = a + b
    q = a / mass.clip(min=1e-50)
    live = g["live"][ix]
    w = live / live.reshape(-1, 2, 5).sum(2).repeat(5, axis=1) * np.where(np.arange(10) < 5, 1, -1)
    parts = {"base": q}
    for key in ["first", "hp", "frag", "trade"]:
        v = x[:, :, NAMES.index(key)]
        swap = np.roll(v.reshape(-1, 2, 5), 1, 2).reshape(-1, 10)
        for k, est in dict(own=v, wrong=swap, team=v.reshape(-1, 2, 5).mean(2).repeat(5, axis=1)).items():
            name = key + "_" + k
            if k != "team":
                offsets[name] = (w * est).sum(1)
            t = np.exp(est[:, I[:25]] - est[:, J[:25]])
            p = q * t / (1 - q + q * t)
            parts[name] = p
            pa = p * mass
            pb = (mass - pa).reshape(-1, 5, 5).swapaxes(1, 2).reshape(-1, 25)
            out["branch_" + name] = (given * np.c_[pa, pb, first[:, 50]]).sum(1)
    for k, v in offsets.items():
        out[k] = expit(logit(win) + v)
    for p in out.values():
        assert ((p >= 0) & (p <= 1)).all()
    # Only the score projection, never a predictor.
    y, yb = sides(gun()["edge"][ix])
    loss = {"duel_" + k: (y * (1 - p) ** 2 + yb * p**2).sum(1) for k, p in parts.items()}
    np.savez(path(s), r=r, **out, **loss)


def score():
    d = development()[0]
    t = gun()
    rows = []
    for s in SPLITS:
        with np.load(path(s)) as z:
            bank = dict(z)
        r = bank.pop("r")
        frame = d.iloc[r]
        win = frame.win.to_numpy()
        duel = t["k"][np.searchsorted(t["r"], r)] >= 0
        rd = frame["round"].to_numpy()
        keys = ["series", "demo", "round"]
        first = ~frame.duplicated(keys).to_numpy()
        for scope, sample in dict(all=r >= 0, start=first, first_half=rd <= 12, second=rd > 12, after=rd >= 5).items():
            if s != "strict" and scope != "all":
                continue
            for task in ["win", "duel"]:
                m = sample & (duel if task == "duel" else True)
                f = frame[m]
                w = weights(f) if task == "win" else np.ones(len(f)) / len(f)
                err = {}
                for k, p in bank.items():
                    if (task == "duel") == k.startswith("duel_"):
                        err[k.removeprefix("duel_")] = p[m] if task == "duel" else (p[m] - win[m]) ** 2
                pairs = [(k, "base") for k in err if k != "base"]
                pairs.extend((k, k.replace("_own", "_wrong")) for k in err if k.endswith("_own"))
                if task == "win":
                    pairs.extend(
                        [("first", "rawfirst"), ("learn", "raw"), ("learn", "previous"), ("first", "previous")]
                    )
                for model, ref in pairs:
                    if scope != "all" and (
                        model not in ["first", "first_own", "previous", "learn", "win", "fight"] or ref != "base"
                    ):
                        continue
                    diff = err[ref] - err[model]
                    rows.append(
                        dict(
                            split=s,
                            scope=scope,
                            task=task,
                            model=model,
                            ref=ref,
                            n=len(f),
                            base=w @ err[ref],
                            score=w @ err[model],
                            gain=w @ diff,
                            **compare(f, diff, w),
                        )
                    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "inletadapt.csv", index=False)
    print(
        df.query("split=='strict' and task=='win' and scope=='all' and ref=='base'")
        .iloc[:16][["model", "base", "score", "gain", "series_low", "series_high"]]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=SPLITS)
    parser.add_argument("--score", action="store_true")
    opt = parser.parse_args()
    if not opt.score:
        for s in [opt.split] if opt.split else SPLITS:
            build(s)
    if not opt.split:
        score()
