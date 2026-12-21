"""Pair and survival tests for openings and counterfire.

Use every held development clock for reply, answer, sequence and
transfer. Reply scores the second opponent kill regardless of side.
Answer requires the victim of the second kill to be the first killer
and the delay to be at most 128 ticks. The no-event mass includes
having no unique opener by +320. No future target filters those tasks.

The given, known_guard and identity scores are retrospective diagnostics.
Given and known_guard reveal the opener and time window. Identity also
reveals that a trade occurs and restricts to at least two legal shooters.
A top-one miss is one unit of loss. These observations never price a
forecast in advance. Tilt the six terminal outcomes using Umberflow,
keeping Umber's timing and player assignments and the 10% Guard share
fixed. Pointwise series intervals hold all fits fixed.
"""

import numpy as np
import pandas as pd
import valenet16 as base
from history16 import OUT, development
from islegrid16 import FILE
from keelnet16 import DEATH, REPLY
from larchnet16 import DIES, LEGAL
from larchnet16 import path as larch
from marshmix16 import norm
from northprior16 import forecast
from oaknet16 import read
from pinescore16 import loss
from reednet16 import RESPONSE
from reednet16 import path as guard
from shoalscore16 import checks
from tarnnet16 import path as prior
from tarnscore16 import pair, score29
from umberflow16 import combine, load, price


def comparisons(mod, s):
    if mod == base:
        tests = [("current", "scan"), ("current", "drive"), ("scan", "drive")]
        if s == "strict":
            tests.extend(
                [
                    ("stone", "screen"),
                    ("screen", "scan"),
                    ("incorrect", "drive"),
                    ("still", "drive"),
                    ("prior", "echo"),
                    ("replace", "echo"),
                    ("drive", "echo"),
                    ("detached", "drive"),
                    ("flat", "drive"),
                    ("single", "drive"),
                ]
            )
        return tests
    tests = [("drive", "member"), ("drive", "pool"), ("drive", "both"), ("pool", "both"), ("member", "both")]
    if s == "strict":
        tests.extend(
            [
                ("zero", "pool"),
                ("drive", "zero"),
                ("wrong", "pool"),
                ("lag", "pool"),
                ("rotate", "member"),
                ("static", "smoke"),
                ("smoke", "member"),
                ("trade", "member"),
                ("repeat", "member"),
            ]
        )
    return tests


def run(z, d, s, rows, mod, name):
    use = z[s + "_test"].any(0)
    r = z["r"][use]
    mask = r >= 0
    frame = d.iloc[r].reset_index(drop=True)
    p = base.first(s, r)
    y = np.eye(29)[z["code"][use]]
    truth = np.eye(6)[z["target"][use]]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"][use])
        a, _, b = f["pos"][use].T
        times = f["delay"][use]
        legal = f["valid"][use]
    known = a < 50
    assert (b[~known] == 50).all()
    other = np.eye(51)[b, :50]
    trade = RESPONSE[z["code"][use]] == 2
    fastr = other * trade[:, None]
    late = times[:, 2] - times[:, 0] > 128
    timed = np.eye(101)[np.where(b == 50, 100, 2 * b + late)]
    condition = np.eye(7)[(z["code"][use] - 1) % 7]
    candidate = DIES[a.clip(max=49)] & LEGAL[a.clip(max=49)] & legal
    members = trade & (candidate.sum(1) > 1)

    def get(file, key):
        with np.load(file) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f[key].astype(float)

    g = get(guard(s, "guard"), "fight")
    old = get(larch(s, "linked"), "cond")
    prev = get(prior(s, "current"), "cond")
    template = 0.5 * (old + prev)
    law = {"umber": 0.9 * forecast(p, template) + 0.1 * g}
    np.testing.assert_allclose(law["umber"], get(OUT / f"umbereval-{s}-local.npz", "blend"), atol=1e-7)
    detail = {}
    trades = {}
    diag = {}
    responses = {}
    who = {}
    keys = mod.MAIN + (mod.TEST if s == "strict" else ())
    if mod != base:
        keys = ("drive", *keys)
    for k in keys:
        file = base.path(s, k) if k == "drive" else mod.path(s, k)
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], r)
            u = f["cond"].astype(float)
            given = f["given"].astype(float)
            after = f["timed"][:, :100].astype(float).reshape(len(r), 50, 2)
            back = f["returns"].astype(float)
        if k == "current":
            np.testing.assert_allclose(u, prev, atol=1e-7)
        np.testing.assert_allclose(after.sum((1, 2)), (p * (1 - u[:, :, :, :2].sum(3))).sum((1, 2)), atol=1e-6)
        np.testing.assert_allclose(back.sum(1), (u[..., 4] * p).sum((1, 2)), atol=1e-6)
        detail[k] = pair(after.sum(2), other)
        trades[k] = pair(back, fastr)
        law[k] = 0.9 * forecast(p, u) + 0.1 * g
        # Diagnostic lookup starts here. Actual IDs never enter law.
        fi = u[np.arange(len(r)), (times[:, 0] >= 64).astype(int), a.clip(max=49)]
        diff = fi - condition
        diag[k] = dict(
            pair=np.square(given - timed).sum(1),
            branch=np.square(diff).sum(1),
            death=(diff @ DEATH) ** 2,
            trade=diff[:, 4] ** 2,
            repeat=(diff @ (REPLY == 1)) ** 2,
        )
        ret = given[:, :100:2] * candidate
        np.testing.assert_allclose(ret.sum(1)[known], fi[known, 4], atol=1e-6)
        responses[k] = pair(ret, fastr)
        actor = norm(ret, 1)
        who[k] = dict(
            miss=(actor.argmax(1) != b).astype(float),
            brier=np.square(actor - fastr).sum(1),
            nll=-np.log((actor * fastr).sum(1).clip(min=1e-9)),
        )
    tests = comparisons(mod, s)
    for task, table, subset in [
        ("reply", detail, mask),
        ("answer", trades, mask),
        ("given", diag, known),
        ("known_guard", responses, known),
        ("identity", who, members),
    ]:
        checks(rows, s, frame, task, table, tests, subset)
    keep = list(mod.MAIN)
    law["mean"] = np.mean([law[k] for k in keep], axis=0)
    keep.append("mean")
    for k in keep:
        law["half_" + k] = 0.5 * (law[k] + law["umber"])
    options = ["umber", *keep, *["half_" + k for k in keep]]
    compare = [("umber", k) for k in options[1:]]
    checks(rows, s, frame, "sequence", {k: score29(q, y) for k, q in law.items()}, tests + compare, mask)
    bank = load(s, r)
    root = get(OUT / f"tarnmass-{s}-local.npz", "team")
    for policy in ("clock", "review"):
        start = price(bank, root, policy)
        adj = {k: combine(price(bank, law[k], policy), start) for k in options}
        np.testing.assert_allclose(adj["umber"], get(OUT / f"umberjoint-{s}-{policy}-local.npz", "blend"), atol=1e-7)
        checks(rows, s, frame, "transfer", {k: loss(v, truth) for k, v in adj.items()}, compare, mask, policy)
        np.savez(OUT / f"{name}-{s}-{policy}-local.npz", r=r, **adj)
    np.savez(OUT / f"{name}-{s}-local.npz", r=r, **{k: law[k] for k in options})


def score(mod, name):
    z = read()
    d = development()[0]
    rows = []
    for s in mod.SPLITS:
        run(z, d, s, rows, mod, name)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
    print(
        df.query("split=='strict' and policy=='review' and ref=='umber' and model=='half_mean'")
        .iloc[:, :14]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    score(base, "valescore")
