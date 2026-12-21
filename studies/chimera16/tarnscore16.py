"""Which opening kills lead to a second kill or a direct trade?

All forecasts use fixed Shoal first-kill time and assignment. The
second model competes over 50 ordered pairs, within and beyond 128
ticks, plus no unique second kill through 320. Report 29-state Brier,
survival and direct trade with a fixed 10% Guard blend. Also report
unblended second-pair, trade and player hazards directly. The no-event
alternative includes no unique opener. A trade requires the next
unique gun kill on the shooter within 128 ticks. Given rows are
retrospective, revealing only which opener and which of the two time
windows occurred. Never use these diagnostics to generate predictions.

Transfer joint probabilities with North's continuation prices and
a fixed half change in log probabilities to Shoalwatch step2. No
independent confirmation. Series uncertainty holds forecasts fixed.
"""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development
from keelnet16 import DEATH, REPLY
from larchnet16 import path as prior
from northearly16 import integrate, shift
from northearly16 import path as price
from northprior16 import forecast
from oaknet16 import read
from reednet16 import FIGHT, RESPONSE
from reednet16 import path as guard
from shoalscore16 import FILE, I, J, checks, loss
from tarnnet16 import MAIN, SPLITS, TEST, first, path


def score29(p, y):
    e = p - y
    return dict(
        sequence=np.square(e).sum(1),
        trade=(e @ (RESPONSE == 2)) ** 2,
        run=(e @ (RESPONSE == 1)) ** 2,
        fall=(e @ (FIGHT >= 3)) ** 2,
        second=(e @ (RESPONSE > 0)) ** 2,
    )


def pair(p, t):
    delta = p - t
    any_ = delta.sum(1) ** 2
    return dict(
        any=any_,
        pair=np.square(delta).sum(1) + any_,
        shooter=np.square(delta @ np.eye(10)[I]).sum(1) + any_,
        victim=np.square(delta @ np.eye(10)[J]).sum(1) + any_,
    )


def run(z, d, s, rows):
    use = z[s + "_test"].any(0)
    r = z["r"][use]
    mask = r >= 0
    frame = d.iloc[r].reset_index(drop=True)
    p = first(s, r)
    y = np.eye(29)[z["code"][use]]
    truth = np.eye(6)[z["target"][use]]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"][use])
        a, _, b = f["pos"][use].T
        times = f["delay"][use]
    known = a < 50
    assert (b[~known] == 50).all()
    other = np.eye(51)[b, :50]
    fastr = other * (RESPONSE[z["code"][use]] == 2)[:, None]
    late = times[:, 2] - times[:, 0] > 128
    timed = np.eye(101)[np.where(b == 50, 100, 2 * b + late)]
    condition = np.eye(7)[(z["code"][use] - 1) % 7]
    with np.load(guard(s, "guard")) as f:
        np.testing.assert_array_equal(r, f["r"])
        g = f["fight"].astype(float)
    with np.load(price(s)) as f:
        np.testing.assert_array_equal(f["r"], r)
        values = f["branch"]
    raw = {}
    mixed = {}
    detail = {}
    trades = {}
    diag = {}
    law = {}
    grid = {}
    keys = MAIN + (TEST if s == "strict" else ())
    for k in ("larch", *keys):
        file = prior(s, "linked") if k == "larch" else path(s, k)
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], r)
            u = f["cond"].astype(float)
            given = f["given"].astype(float)
            if k != "larch":
                after = f["timed"][:, :100].astype(float).reshape(len(r), 50, 2)
                back = f["returns"].astype(float)
                np.testing.assert_allclose(after.sum((1, 2)), (p * (1 - u[:, :, :, :2].sum(3))).sum((1, 2)), atol=1e-6)
                np.testing.assert_allclose(back.sum(1), (u[..., 4] * p).sum((1, 2)), atol=1e-6)
                detail[k] = pair(after.sum(2), other)
                trades[k] = pair(back, fastr)
        # The given lookup is a diagnostic only.
        fi = u[np.arange(len(r)), (times[:, 0] >= 64).astype(int), a.clip(max=49)]
        diff = fi - condition
        diag[k] = dict(
            pair=np.square(given - timed).sum(1),
            branch=np.square(diff).sum(1),
            death=(diff @ DEATH) ** 2,
            trade=diff[:, 4] ** 2,
            repeat=(diff @ (REPLY == 1)) ** 2,
        )
        q = forecast(p, u)
        raw[k] = score29(q, y)
        law[k] = 0.9 * q + 0.1 * g
        mixed[k] = score29(law[k], y)
        grid[k] = integrate(law[k], values)
    with np.load(OUT / f"shoalscore-{s}-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        np.testing.assert_allclose(f["mix_time_team"], law["larch"], atol=1e-7)
    for k in MAIN:
        tag = "half_" + k
        law[tag] = 0.5 * (law[k] + law["larch"])
        mixed[tag] = score29(law[tag], y)
        grid[tag] = integrate(law[tag], values)
    tests = [("blank", "current"), ("current", "full"), ("blank", "full")]
    tests += [(k, "full" if k in ("swap", "stale") else "current") for k in TEST if k in keys]
    alt = tests + [("larch", k) for k in MAIN]
    blend = alt + [("larch", "half_" + k) for k in MAIN] + [("half_blank", "half_current")]
    checks(rows, s, frame, "given", diag, alt, known)
    checks(rows, s, frame, "reply", detail, tests, mask)
    checks(rows, s, frame, "answer", trades, tests, mask)
    checks(rows, s, frame, "raw", raw, alt, mask)
    checks(rows, s, frame, "guard", mixed, blend, mask)
    for policy in ("clock", "review"):
        with np.load(OUT / f"shoalwatch-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(f["r"], r)
            prev = f["step2"]
        adjusted = {k: shift(prev, v, grid["larch"], 0.5) for k, v in grid.items()}
        np.testing.assert_allclose(adjusted["larch"], prev, atol=1e-7)
        compare = [("larch", k) for k in (*MAIN, "half_current", "half_full")]
        checks(rows, s, frame, "transfer", {k: loss(v, truth) for k, v in adjusted.items()}, compare, mask, policy)
        np.savez(OUT / f"tarnscore-{s}-{policy}-local.npz", r=r, **{k: adjusted[k] for k in MAIN})
    np.savez(OUT / f"tarnscore-{s}-local.npz", r=r, **{k: law[k] for k in MAIN})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--strict", action="store_true")
    args = p.parse_args()
    z = read()
    d = development()[0]
    rows = []
    for s in ("strict",) if args.strict else SPLITS:
        run(z, d, s, rows)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / ("tarntrial.csv" if args.strict else "tarnscore.csv"), index=False, float_format="%.10f")
    print(
        df.query("policy=='review' and split=='strict' and ref in ['blank','larch'] and model=='current'")
        .iloc[:, :14]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
