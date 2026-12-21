"""Forecast and integrate the first two gun kills. Development only.

Score ordered pairs with an outside state for no unique event. Hold
the opening law fixed to compare marginal second-kill and trade pairs.
In sequence tests factor timing from allocation, use model averages
before recombination, and integrate over all openers with no observed
events at inference. Keep Wake's last tenth of the forecast. Test the
resulting change in expected T-win probability using Wake's own
continuation forecasts at 25% strength on Birchblend Both. Uniform
clock scores and round review weights are reported separately.
Series bootstrap intervals are pointwise, conditional on the fitted
models. Development panels overlap.
"""

import numpy as np
import pandas as pd
from birchnet16 import AGAIN, MAIN, MORE, SPLITS, TEST, after, path
from history16 import OUT, development
from islegrid16 import FILE
from larchearly16 import LINK, WIN
from larchnet16 import path as larch
from northprior16 import forecast
from oaknet16 import read
from reednet16 import RESPONSE
from shoalscore16 import EDGES, checks, event, label
from tarnnet16 import path as tarn
from tarnscore16 import pair, score29
from umberpeek16 import path as peek
from umberscore16 import replace
from valenet16 import first
from valenet16 import path as vale
from wakenet16 import path as wake
from yarncheck16 import metrics


def run(z, d, s, rows, reply):
    use = z[s + "_test"].any(0)
    r = z["r"][use]
    n = len(r)
    mask = r >= 0
    frame = d.iloc[r].reset_index(drop=True)
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"][use])
        a, h, b = f["pos"][use].T
        delay = f["delay"][use]
    y = label(a, np.searchsorted(EDGES, delay[:, 0], side="right"), 4)
    hurt = label(h, (delay[:, 1] >= 64).astype(int), 2)
    trade = RESPONSE[z["code"][use]] == 2
    actual = np.eye(51)[b, :50]
    fast = actual * trade[:, None]
    goal = np.eye(29)[z["code"][use]]

    def get(file, k):
        with np.load(file) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f[k].astype(float)

    mass = {}
    hit = {}
    for k in ("drive", *MAIN, *(TEST if s == "strict" else ())):
        file = peek(s, k) if k == "drive" else path(s, k)
        mass[k] = get(file, "p260")
        if k != "direct":
            hit[k] = get(file, "hit260")
    mass["umber"] = np.mean([mass["drive"], get(peek(s, "scan"), "p260"), get(peek(s, "direct"), "p260")], 0)
    mass["blend"] = np.mean([mass[k] for k in MAIN], 0)
    hit["blend"] = 0.5 * (hit["line"] + hit["sync"])
    pairs = [("drive", "sync"), ("drive", "blend"), ("line", "sync"), ("direct", "sync"), ("umber", "blend")]
    if s == "strict":
        pairs.extend([(k, "sync") for k in TEST] + [("prior", "hear"), ("swap", "hear"), ("blank", "line")])
    checks(rows, s, frame, "kill", {k: event(v, y) for k, v in mass.items()}, pairs, mask)
    checks(
        rows,
        s,
        frame,
        "damage",
        {k: event(v, hurt) for k, v in hit.items()},
        [(k, j) for k, j in pairs if k in hit and j in hit],
        mask,
    )
    if not reply:
        return
    p = first(s, r)
    np.testing.assert_allclose(p.sum(2), mass["umber"].reshape(n, 2, -1).sum(2), atol=1e-6)
    cond = {}
    second = {}
    answer = {}
    for key in ("drive", *AGAIN, *(MORE if s == "strict" else ())):
        file = vale(s, key) if key == "drive" else after(s, key)
        q = get(file, "cond")
        cond[key] = q
        e = get(file, "timed")[:, :100].reshape(n, 50, 2).sum(2)
        f = get(file, "returns")
        np.testing.assert_allclose(f.sum(1), (p * q[:, :, :, 4]).sum((1, 2)), atol=1e-6)
        second[key] = pair(e, actual)
        answer[key] = pair(f, fast)
    checks(rows, s, frame, "second", second, [(k, "sync") for k in second if k != "sync"], mask)
    checks(rows, s, frame, "trader", answer, [(k, "sync") for k in answer if k != "sync"], mask)
    old = 0.5 * (get(larch(s, "linked"), "cond") + get(tarn(s, "current"), "cond"))
    fresh = 0.5 * (cond["line"] + cond["sync"])
    new = mass["blend"].reshape(n, 2, 2, 50).sum(2)
    timed = replace(p, new)
    pool = 0.5 * (p + timed)
    aux = get(wake(s, "joint"), "fight")

    def combine(v, u):
        return 0.9 * forecast(v, u) + 0.1 * aux

    laws = dict(
        wake=combine(p, old),
        time=combine(timed, old),
        actors=combine(new, old),
        reply=combine(p, fresh),
        full=combine(new, fresh),
        half=combine(pool, 0.5 * (old + fresh)),
        chain=combine(timed, fresh),
        mix=combine(pool, old),
    )
    np.testing.assert_allclose(laws["wake"], get(OUT / f"wakescore-{s}-local.npz", "joint"), atol=1e-6)
    tests = [("wake", k) for k in laws if k != "wake"] + [("time", "actors"), ("time", "chain"), ("chain", "full")]
    checks(rows, s, frame, "combined", {k: score29(v, goal) for k, v in laws.items()}, tests, mask)
    prices = get(wake(s, "joint"), "byfight") @ WIN
    delta = {k: 0.25 * ((v - laws["wake"]) * prices).sum(1) for k, v in laws.items()}
    for policy in ("review", "clock"):
        base = get(OUT / f"birchblend-{s}-{policy}-local.npz", "both")
        flow = get(OUT / f"yarnflow-{s}-{policy}-local.npz", "relay_none") @ LINK
        values = {k: (base + v).clip(flow[:, 3], 1 - flow[:, 2]) for k, v in delta.items()}
        np.testing.assert_allclose(values["wake"], base, atol=1e-7)
        checks(
            rows,
            s,
            frame,
            "winner",
            {k: metrics(frame.win.to_numpy(), v) for k, v in values.items()},
            tests,
            mask,
            policy,
        )
    np.savez(OUT / f"birchscore-{s}-local.npz", r=r, **laws)


def main():
    rows = []
    z = read()
    d = development()[0]
    for s in SPLITS:
        run(z, d, s, rows, True)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "birchscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
