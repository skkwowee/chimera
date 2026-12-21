"""How much does each firing-line model improve actor, timing and value?

Use all scheduled development pauses. A tie or absence has its own
outside mass. Score first ordered pair and time, then recombine the
two-window incidence and player probabilities with the earlier models.
Keep the 50:50 Larch / Tarn conditional for trades and survival, plus
10% Reed Guard. 'blend' averages all three main predictions before
factoring, including direct. 'blend' by itself changes only timing.
'roster' changes the exact participants within each side too. 'side'
keeps old players within a side but adopts the new side probabilities.
'actors' transfers all player and side assignments. 'early' changes
those assignments in just the first second. No true event is supplied.

Test a correction from the 29 branches to the +15s state and eventual
winner, using held development prices. Curve is evaluated at each law.
Tilt half the log-mass change between constrained valuations on the new
and old laws. Keep all baseline probabilities on a common set of rows.
Series intervals condition on fixed fits. All searches are exploratory.
"""

import numpy as np
import pandas as pd
import umbernet16 as route
from history16 import OUT, development
from islegrid16 import FILE
from larchnet16 import path as larch
from marshmix16 import norm
from northearly16 import shift
from northprior16 import forecast
from oaknet16 import read
from pinescore16 import loss
from reednet16 import path as guard
from shoalscore16 import EDGES, checks, event, label
from tarnnet16 import first
from tarnnet16 import path as response
from tarnscore16 import score29
from tarnwave16 import path as old
from umberflow16 import load, price


def replace(old, new):
    return norm(old, 2) * new.sum(2, keepdims=True)


def combine(p, b):
    n = len(p)
    q = b.reshape(n, 2, 2, 50).sum(2)
    timed = replace(p, q)
    t = timed.reshape(n, 4, 25)
    v = q.reshape(n, 4, 25)
    roster = replace(v, t).reshape(timed.shape)
    side = replace(t, v).reshape(timed.shape)
    early = timed.copy()
    early[:, 0] = q[:, 0]
    return dict(blend=timed, roster=roster, side=side, actors=q, early=early, half=0.5 * (timed + q))


def run(z, d, s, rows, mod, name):
    use = z[s + "_test"].any(0)
    r = z["r"][use]
    n = len(r)
    frame = d.iloc[r].reset_index(drop=True)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(f["r"][use], r)
        slot = f["pos"][use]
        delay = f["delay"][use]
    y = label(slot[:, 0], np.searchsorted(EDGES, delay[:, 0], side="right"), 4)
    h = label(slot[:, 1], (delay[:, 1] >= 64).astype(int), 2)
    p = first(s, r)

    def get(file, key):
        with np.load(file) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f[key].astype(float)

    test = mod.TEST if s == "strict" else ()
    g = get(guard(s, "guard"), "fight")
    cond = 0.5 * (get(larch(s, "linked"), "cond") + get(response(s, "current"), "cond"))
    kill = {}
    hit = {}
    mass = {}
    timing = {}
    base = ["nav"]
    if mod != route:
        base += ["assist"]
    for k in (*base, *mod.MAIN, *test):
        file = old(s, "nav") if k == "nav" else route.path(s, k) if k == "assist" else mod.path(s, k)
        v = get(file, "p260")
        mass[k] = v
        kill[k] = event(v, y)
        if k != "direct":
            hit[k] = event(get(file, "hit260"), h)
        timing[k] = replace(p, v.reshape(n, 2, 2, 50).sum(2))
    blend = np.mean([mass[k] for k in mod.MAIN], axis=0)
    kill["blend"] = event(blend, y)
    a, b, c = mod.MAIN
    tests = [("nav", k) for k in (*mod.MAIN, "blend")] + [(a, b), (c, b)]
    strict = []
    if mod == route:
        strict = [(k, "assist") for k in test]
    else:
        tests += [("assist", b)]
        if test:
            strict = [
                ("stone", "screen"),
                ("screen", "scan"),
                ("still", "forward"),
                ("backward", "forward"),
                ("earlier", "forward"),
                ("forward", "drive"),
                ("incorrect", "drive"),
                ("forward", "echo"),
                ("prior", "echo"),
                ("replace", "echo"),
            ]
    tests.extend(strict)
    mask = r >= 0
    checks(rows, s, frame, "kill", kill, tests, mask)
    checks(rows, s, frame, "damage", hit, [(a, b) for a, b in tests if a in hit and b in hit], mask)
    other = combine(p, blend)
    timing.update(other)
    truth = y.reshape(n, 2, 2, 50).sum(2)
    compare = tests + [("blend", k) for k in other if k != "blend"]
    checks(rows, s, frame, "assign", {k: event(v, truth) for k, v in timing.items()}, compare, mask)
    law = {k: 0.9 * forecast(v, cond) + 0.1 * g for k, v in timing.items()}
    np.testing.assert_allclose(law["nav"], get(OUT / f"tarnmass-{s}-local.npz", "nav_half"), atol=1e-7)
    truth = np.eye(29)[z["code"][use]]
    extra = [("nav", k) for k in other if k != "blend"]
    checks(rows, s, frame, "sequence", {k: score29(q, truth) for k, q in law.items()}, compare + extra, mask)
    ref = get(OUT / f"tarnmass-{s}-local.npz", "team")
    bank = load(s, r)
    target = np.eye(6)[z["target"][use]]
    keep = ("nav", *mod.MAIN, *other)
    for policy in ("clock", "review"):
        start = price(bank, ref, policy)
        prev = start["curve"]
        np.testing.assert_allclose(prev, get(OUT / f"tarnearly-{s}-{policy}-local.npz", "curve"), atol=1e-7)
        adjusted = {"base": prev}
        for k in keep:
            v = price(bank, law[k], policy)
            adjusted[k] = v["curve"]
            adjusted["tilt_" + k] = shift(prev, v["guard"], start["guard"], 0.5)
        tests = [("base", k) for k in adjusted if k != "base"] + [("nav", "blend"), ("tilt_nav", "tilt_blend")]
        checks(rows, s, frame, "transfer", {k: loss(v, target) for k, v in adjusted.items()}, tests, mask, policy)
        np.savez(OUT / f"{name}-{s}-{policy}-local.npz", r=r, **adjusted)
    np.savez(OUT / f"{name}-{s}-local.npz", r=r, first=blend, **{k: law[k] for k in keep})


def study(mod, name):
    z = read()
    d = development()[0]
    rows = []
    for s in mod.SPLITS:
        run(z, d, s, rows, mod, name)
        print(s, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"{name}.csv", index=False, float_format="%.10f")
    print(
        df.query("split=='strict' and policy=='review' and ref=='nav' and model=='blend'")
        .iloc[:, :14]
        .round(7)
        .to_string(index=False)
    )


if __name__ == "__main__":
    study(route, "umberscore")
