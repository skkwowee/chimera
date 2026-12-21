"""Will the first gun kill take out the nearest CT and leave support?

Cross Birch's first killer, timing, trade and survival probabilities
with Aspen's conditional chance of a replacement. Individual laws use
only through-pause information from spectator development features.
The event requires play continuing preplant at +5 with the original
nearest CT killed first, and a different CT then covering the focus.
This does not require the other CT to have moved or traded the kill.

Under an independence approximation multiply estimated continuation
and replacement given death by the first-kill probabilities. Compare
to requiring only a death and replacement, swapping target identity,
shuffling the shooter or the replacement, and pooling the timing.
Positive gain favors model. Series intervals hold predictions fixed.
"""

import numpy as np
import pandas as pd
from aspennet16 import SPLITS, path
from birchnet16 import MAIN, after
from birchnet16 import path as kill
from cedargrid16 import FILE
from cedarnet16 import path as old
from gapfresh16 import rotate
from history16 import OUT, development
from islegrid16 import FILE as GRID
from islegrid16 import I, J
from keelnet16 import DEATH, REPLY
from larchnet16 import path as larch
from oaknet16 import read
from shoalscore16 import checks
from tarnnet16 import path as tarn
from umberscore16 import replace
from valenet16 import first


def law(s, r):
    def get(file, key):
        with np.load(file) as f:
            np.testing.assert_array_equal(f["r"], r)
            return f[key].astype(float)

    start = first(s, r)
    blend = np.mean([get(kill(s, k), "p260") for k in MAIN], 0).reshape(len(r), 2, 2, 50).sum(2)
    start = 0.5 * (start + replace(start, blend))
    response = np.mean(
        [get(file, "cond") for file in (larch(s, "linked"), tarn(s, "current"), after(s, "line"), after(s, "sync"))], 0
    )
    return start[..., None] * response


def run(rows, d, z, c, s):
    ix = z[s + "_test"].any(0)
    r = z["r"][ix]
    frame = d.iloc[r].reset_index(drop=True)
    mask = z["known"][ix]
    live = z["live"][ix]
    n = len(r)
    ref = c["old"][ix]
    u = np.arange(n)
    with np.load(GRID) as f:
        np.testing.assert_array_equal(r, f["r"][ix])
        edge = f["pos"][ix, 0]
    first_hit = np.r_[J, -1][edge] == ref
    y = (c["state"][ix] == 3) & first_hit
    goal = np.zeros((n, 2, 5, 7))
    code = z["code"][ix]
    goal[u[y], (code[y] - 1) // 14, I[edge[y]], (code[y] - 1) % 7] = 1
    slot = np.eye(6)[c["slot"][ix], :5] * y[:, None]
    other = rotate(live)
    order = rotate(live & ~c["anchor"][ix])
    p = law(s, r)
    np.testing.assert_array_equal(I[:25], np.repeat(np.arange(5), 5))
    np.testing.assert_array_equal(J[:25], np.tile(np.arange(5) + 5, 5))
    p = p[:, :, :25].reshape(n, 2, 5, 5, 7)

    def directed(a):
        return p[u, :, :, a - 5]

    hit = directed(ref)

    def fetch(file):
        with np.load(file) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f["state"].astype(float), f["who"][:, 1].astype(float)

    state, roles = [0.5 * (a + b) for a, b in zip(fetch(path(s, "race")), fetch(path(s, "direct")), strict=True)]
    cedar, base = fetch(old(s, "link"))

    def scale(q, who):
        return who * (q[:, :5].sum(1) / q[:, 3:5].sum(1).clip(min=1e-9))[:, None]

    a = scale(state, roles)
    p0 = scale(cedar, base)

    def assess(joint, backup):
        # joint is the unnormalized law of a kill of the incumbent.
        chosen = joint * backup.sum(1)[:, None, None, None]
        where = backup * joint.sum((1, 2, 3))[:, None]
        error = chosen - goal
        gap = error.sum((1, 2, 3))
        q = error.sum((1, 2))

        def sq(x):
            return (x.reshape(n, -1) ** 2).sum(1) + gap**2

        return dict(
            event=gap**2,
            all=sq(error),
            shooter=sq(error.sum((1, 3))),
            timing=sq(error.sum((2, 3))),
            trade=(q @ (REPLY == 2)) ** 2,
            survives=(q @ ~DEATH) ** 2,
            slot=sq(where - slot),
        )

    # Permute only within live players. Exclude the reference from
    # replacement rotation. Keep all dead slots at zero.
    v = np.arange(10)
    shoot = np.where(live, other, v)[:, :5]
    sub = np.where(live & ~c["anchor"][ix], order, v)[:, 5:] - 5
    b = a[u[:, None], sub]
    swapped = hit.transpose(0, 2, 1, 3)[u[:, None], shoot].transpose(0, 2, 1, 3)
    avg = np.repeat(hit.mean(1, keepdims=True), 2, axis=1)
    all_deaths = hit / hit.sum((1, 2, 3), keepdims=True).clip(min=1e-12)
    bank = dict(
        cedar=assess(hit, p0),
        model=assess(hit, a),
        victim=assess(directed(other[u, ref]), a),
        shooter=assess(swapped, a),
        role=assess(hit, b),
        time=assess(avg, a),
        death=assess(all_deaths, roles),
    )
    tests = [(k, "model") for k in bank if k != "model"]
    checks(rows, s, frame, "all", bank, tests, mask, "clock")
    checks(rows, s, frame, "near", bank, tests, mask & c["near"][ix], "clock")
    risk = hit.sum((1, 2, 3)) * a.sum(1)
    for cut in (0, 0.025, 0.05, 0.1, 0.2):
        k = mask & (risk >= cut)
        if not k.any():
            continue
        rows.append(
            dict(
                split=s,
                scope="alerts",
                model="model",
                policy="clock",
                task="event",
                n=int(k.sum()),
                cut=cut,
                mean=risk[k].mean(),
                observed=y[k].mean(),
                hits=y[k].sum(),
                traded=goal[k, :, :, 4].sum(),
                survived=goal[k][:, :, :, ~DEATH].sum(),
                winner=frame.win.to_numpy()[k & y].mean() if (k & y).any() else np.nan,
            )
        )
    np.savez(
        OUT / f"aspenjoin-{s}-local.npz",
        r=r,
        risk=risk,
        previous=hit.sum((1, 2, 3)) * p0.sum(1),
        who=hit.sum((1, 2, 3))[:, None] * a,
        vacancy=hit.sum((1, 2, 3)) * (state[:, :5].sum(1) - a.sum(1)),
    )
    print(s, y.sum(), int((mask & first_hit).sum()), flush=True)


if __name__ == "__main__":
    d = development()[0]
    z = read()
    rows = []
    with np.load(FILE) as f:
        c = {k: f[k] for k in ("anchor", "old", "near", "slot", "state")}
    for s in SPLITS:
        run(rows, d, z, c, s)
    pd.DataFrame(rows).to_csv(OUT / "aspenjoin.csv", index=False, float_format="%.10f")
