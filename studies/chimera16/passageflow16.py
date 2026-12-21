"""Fifteen seconds from the pause. Plant, no-plant CT or T win, or still live.

Estimate plant, end given no plant, then T win given an end. In a second
model condition on the first two firearm casualties and the five-second
C4 outcome. Use actual branches for fitting only. Integrate all 224
predicted branches. A prior plant remains one, a wipe without a plant
ends the round, and non-plant continuation is impossible at the deadline.
The simple model gets that deadline constraint too.
"""

import numpy as np
import pandas as pd
from breachfield16 import fields
from breachgrid16 import MASK, grid
from commitjoint16 import fitlog
from commitstrict16 import compare
from history16 import OUT, development, load_forecasts
from passagegrid16 import read
from replymix16 import load
from scipy.special import expit
from volleyfirst16 import folds

LOST = MASK.reshape(56, 2, 5).sum(2)
ACCESS = 3 * np.eye(4)[:, 1:]


def labels(t, dt=15):
    y = t[f"y{dt}"]
    return np.eye(4)[y - (y >= 2).astype(int)]


def inputs(f, t):
    r = t["r"]
    with np.load(OUT / "passagerace-local.npz") as z:
        np.testing.assert_array_equal(r, z["r"])
        race = z["x"]
    route = np.c_[f["state"], f["route"], f["velocity"], f["face"], f["lane"], race]
    end = np.c_[t["end"], f["state"], f["route"], race]
    return [np.c_[route, t["end"]], end, np.c_[end, f["lane"]]]


def losses(f, swap=False):
    return np.concatenate([f["count"], f["swapped" if swap else "names"]], axis=2)


def forecast(x, truth, b, f, t, a, v, extra=None, dt=15):
    code = b["code"]
    stage = b["state"]
    idx = np.flatnonzero(a)
    at_risk = t["left"] > dt
    plant = truth[:, 1] > 0
    end = truth[:, 2:].sum(1) > 0
    won = truth[:, 3] > 0
    cond = [~plant & at_risk, end]
    look = np.ones(len(a), bool) if extra is None else stage != 3
    size = f["state"][v, 3:5]
    broad = size[:, None, :] - LOST
    predictions = []
    for design, eligible, target in zip(x, [look, *cond], [plant, end, won], strict=True):
        u = idx[eligible[idx]]
        train = design[u]
        width = train.shape[1]
        if extra is not None:
            train = np.c_[train, extra[u, code[u]], ACCESS[stage[u]]]
        m = fitlog(train, target[u], 0.12)
        beta = m.coef_[0]
        fixed = design[v] @ beta[:width] + m.intercept_[0]
        if extra is None:
            p = expit(fixed[:, None, None])
        else:
            shift = extra[v] @ beta[width:-3]
            p = expit(fixed[:, None, None] + shift[:, :, None] + ACCESS @ beta[-3:])
        predictions.append(p)
    take, stop, side = predictions
    stop[~at_risk[v]] = 1
    if extra is not None:
        t_out = broad[:, :, 0] <= 0
        ct_out = broad[:, :, 1] <= 0
        wipe = t_out | ct_out
        take[wipe] = 0
        stop[wipe] = 1
        side[t_out] = 0
        side[ct_out] = 1
        take[:, :, 3] = 1
    dead = (1 - take) * stop
    return np.stack([(1 - take) * (1 - stop), take, dead * (1 - side), dead * side], axis=-1)


def grade(frame, y, bank, pairs, split, scope):
    w = np.ones(len(y)) / len(y)
    rows = []
    for key, mat in dict(
        joint=np.eye(4),
        plant=np.eye(4)[:, 1:2],
        end=np.eye(4)[:, 2:].sum(1, keepdims=True),
        ct=np.eye(4)[:, 2:3],
        t=np.eye(4)[:, 3:],
    ).items():
        if scope != "all" and key not in ("joint", "plant"):
            continue
        err = {k: (((p - y) @ mat) ** 2).sum(1) for k, p in bank.items()}
        for model, ref in pairs:
            gain = err[ref] - err[model]
            rows.append(
                dict(
                    split=split,
                    scope=scope,
                    task=key,
                    model=model,
                    ref=ref,
                    n=len(y),
                    base=w @ err[ref],
                    brier=w @ err[model],
                    gain=w @ gain,
                    truth=(y @ mat)[:, 0].mean(),
                    predicted=(bank[model] @ mat)[:, 0].mean(),
                    **compare(frame, gain, w),
                )
            )
    return rows


def main():
    d = development()[0]
    n = len(load_forecasts()[0])
    t = read()
    b = grid()
    f = fields()
    r = t["r"]
    np.testing.assert_array_equal(r, b["r"])
    np.testing.assert_array_equal(r, f["r"])
    truth = labels(t)
    x = inputs(f, t)
    change = losses(f)
    rows = []
    for split in ["strict", "maps", "teams", "extra"]:
        use, groups = folds(d, r, n, split)
        mass = load("breachgrid", split, r[use])
        flow = load("breachflow", split, r[use])
        q = mass["pressure"][:, :, None] * flow["table"]
        bank = {
            k: np.zeros((use.sum(), 4))
            for k in ["full", "direct", "independent", "flat", "attack", "none", "diagnostic"]
        }
        raw = np.empty((use.sum(), 56, 4, 4), dtype="f")
        for it, (a, v) in enumerate(groups):
            assert not (a & v).any()
            loc = v[use]
            direct = forecast(x, truth, b, f, t, a, v)
            z = forecast(x, truth, b, f, t, a, v, change)
            bank["direct"][loc] = direct[:, 0, 0]
            raw[loc] = z
            bank["diagnostic"][loc] = z[np.arange(len(z)), b["code"][v], b["state"][v]]
            bank["full"][loc] = (q[loc, :, :, None] * z).sum((1, 2))
            bank["attack"][loc] = (mass["attack"][loc, :, None, None] * flow["table"][loc, :, :, None] * z).sum((1, 2))
            shared = (mass["pressure"][loc, :, None, None] * z).sum(1)
            bank["independent"][loc] = (shared * flow["full"][loc, :, None]).sum(1)
            bank["flat"][loc] = (shared * flow["direct"][loc, :, None]).sum(1)
            bank["none"][loc] = z[:, 0, 0]
            if it % 20 == 0:
                print(split, it, flush=True)
        for p in bank.values():
            np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        np.savez(
            OUT / f"passageflow-{split}-local.npz",
            r=r[use],
            table=raw,
            **{k: p for k, p in bank.items() if k != "diagnostic"},
        )
        pairs = [("full", key) for key in bank if key not in ("full", "diagnostic")] + [("diagnostic", "full")]
        scopes = {"all": use}
        if split == "strict":
            scopes.update(away=~b["already"], near=b["already"], core=r < n, extra=r >= n, deadline=t["left"] <= 15)
        for scope, mask in scopes.items():
            rows.extend(
                grade(
                    d.iloc[r[mask]],
                    truth[mask],
                    {k: p[mask[use]] for k, p in bank.items()},
                    pairs if scope == "all" else pairs[:2],
                    split,
                    scope,
                )
            )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "passageflow.csv", index=False)
    print(df.query("split=='strict' and scope=='all' and ref=='direct'").iloc[:, :9].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
