"""Extend destination geometry to all preplant clocks on both teams.

For each live player predict being alive and within 650 units by raw
route to the current focus five seconds later, without intervening plant
or round end. Four missing continuing snapshots are removed from fitting
and scoring of this endpoint. Each model shares separate coefficients
by side across all players and uses train-only normal equations. Compare
to the forecasts of Wake and test a fixed half mixture. No new feature
uses the realized destination or round length.

For a spectator estimate of winner value, change T win by the summed
increase of T presence minus CT presence. Keep the two stage adjustments
from Cedarstart and Cedarflow outside this test. Directional controls and
the incidental position of the carrier are assessed at the same pause.
Series intervals condition on fitted scores. Development only.
"""

import numpy as np
import pandas as pd
from cedargrid16 import FILE as BOARD
from cedarpaths16 import FILE
from gapfresh16 import rotate
from history16 import OUT, development
from larchearly16 import LINK
from oaknet16 import SPLITS, read
from shoalscore16 import checks
from yarncheck16 import metrics


def inputs(d, h, z):
    r = z["r"]
    live = z["live"]
    focus = z["focus"]
    with np.load(FILE) as f:
        np.testing.assert_array_equal(r, f["r"])
        x = f["x"]
    with np.load(BOARD) as f:
        np.testing.assert_array_equal(r, f["r"])
        dist = f["dist"]
        threat = f["main"][:, :, 16:19]
    with np.load(OUT / "wakeroute-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        route = f["dist"]
    row = np.arange(len(r))
    arc = route[row, focus]
    away = route[row, 1 - focus, -1]
    a, b, c = (np.exp(-arc[:, k] / 850) for k in (-1, -3, -5))
    base = np.exp(-dist / 850)
    home = dist <= 650
    motion = h[r, -1, :, :3] - h[r, -2, :, :3]
    speed = (np.linalg.norm(motion, axis=2) / 125).clip(0, 1.5)
    gear = h[r, -1]
    carry = z["carrier"]
    clock = d.seconds.to_numpy()[r, None] / 100
    size = live.reshape(-1, 2, 5).sum(2)

    def side(v):
        return np.repeat(v, 5, axis=1)

    close = side(home.reshape(-1, 2, 5).sum(2))
    strength = side(size)
    foe = side(size[:, ::-1])
    time = np.broadcast_to(clock, live.shape)
    common = np.stack(
        [
            np.ones_like(base),
            base,
            base**2,
            home,
            a,
            a * a,
            a * home,
            np.exp(-away / 850),
            speed,
            speed**2,
            gear[:, :, 5] / 100,
            gear[:, :, 7] / 5000,
            strength,
            foe,
            close,
            time,
            time**2,
            a * time,
            carry,
            carry * a,
            home * carry,
            home * close,
        ],
        2,
    )
    rate = np.stack([a - b, b - c, (a - b) * home, (a - b) * a, (a - b) * speed, (a - b) * carry], 2)
    v = x[:, :, :, :, 0]
    scaled = x[:, :, :, :, 1]

    def channels(p):
        return np.concatenate([v[:, :, :, p].reshape(*live.shape, -1), scaled[:, :, :, p].reshape(*live.shape, -1)], 2)

    equal = channels([0])
    direction = channels([1, 2, 3, 5])
    peer = direction[row[:, None], rotate(live)]
    # Match the number of active inputs in the forward, reversed and
    # neutral motion checks by using a single directional pair each.
    parts = [common, rate, threat, equal, direction, peer, channels([3]), channels([4]), channels([1]), channels([2])]
    specs = dict(
        base=[0, 1, 2],
        neutral=[0, 1, 2, 3],
        graph=[0, 1, 2, 3, 4],
        other=[0, 1, 2, 3, 5],
        forward=[0, 1, 2, 3, 6],
        reverse=[0, 1, 2, 3, 7],
        velocity=[0, 1, 2, 3, 8],
        aim=[0, 1, 2, 3, 9],
    )
    obs = np.concatenate(parts, 2).astype(float)
    fields = np.split(np.arange(obs.shape[2]), np.cumsum([w.shape[2] for w in parts])[:-1])
    assert np.isfinite(obs[live]).all()
    return obs, {k: np.concatenate([fields[i] for i in sel]) for k, sel in specs.items()}


def solve(z, d, x, spec):
    order = d.groupby(["series", "demo"]).ngroup().to_numpy()[z["r"]]
    _, sample, group = np.unique(order, return_index=True, return_inverse=True)
    result = {s: {k: np.zeros(z["live"].shape) for k in spec} for s in SPLITS}
    for j in (0, 5):
        r, i = np.where(z["live"][:, j : j + 5])
        i += j
        obs = x[r, i]
        y = z["aux"][r, i, 0]
        frame = group[r]
        blocks = [np.flatnonzero((frame == v) & z["known"][r]) for v in range(len(sample))]
        stat = np.stack([obs[k].T @ obs[k] for k in blocks])
        target = np.stack([obs[k].T @ y[k].astype(float) for k in blocks])
        for s in SPLITS:
            tr = z[s + "_train"]
            te = z[s + "_test"]
            assert not (tr & te).any()
            for train, test in zip(tr, te, strict=True):
                np.testing.assert_array_equal(train[sample][group], train)
                np.testing.assert_array_equal(test[sample][group], test)
                apply = test[r]
                mask = train[sample]
                a = stat[mask].sum(0)
                b = target[mask].sum(0)
                for key, idx in spec.items():
                    ridge = np.eye(len(idx)) * 12
                    ridge[0, 0] = 0
                    w = np.linalg.solve(a[np.ix_(idx, idx)] + ridge, b[idx])
                    result[s][key][r[apply], i[apply]] = (obs[apply][:, idx] @ w).clip(0.001, 0.999)
    return result


def test(d, z, outputs, s, rows):
    ix = z[s + "_test"].any(0)
    r = z["r"][ix]
    frame = d.iloc[r].reset_index(drop=True)
    truth = z["aux"][ix, :, 0]
    live = z["live"][ix]
    p = {k: v[ix] for k, v in outputs.items()}
    with np.load(OUT / f"wakesite-{s}-readout-local.npz") as f:
        np.testing.assert_array_equal(r, f["r"])
        p["wake"] = f["fate"][:, :, 3].astype(float)
    p["half"] = 0.5 * (p["graph"] + p["wake"])
    for v in p.values():
        np.testing.assert_array_equal(v > 0, live)

    def loss(v):
        err = (truth - v) ** 2
        return dict(
            T=err[:, :5].sum(1) / live[:, :5].sum(1),
            CT=err[:, 5:].sum(1) / live[:, 5:].sum(1),
            all_players=err.sum(1) / live.sum(1),
            net=np.square((truth - v).sum(1)),
        )

    tests = [(k, "graph") for k in ("base", "neutral", "other", "wake")] + [
        ("wake", "half"),
        ("reverse", "forward"),
        ("neutral", "aim"),
        ("neutral", "velocity"),
        ("neutral", "forward"),
    ]
    view = {k: loss(v) for k, v in p.items()}
    first = frame.seconds.to_numpy() == 10
    for name, mask in [("all", r >= 0), ("later", ~first), ("start", first)]:
        checks(rows, s, frame, "presence_" + name, view, tests, mask & z["known"][ix], "clock")
    delta = {}
    sign = np.array([1] * 5 + [-1] * 5)
    for k in ("graph", "neutral", "other", "forward", "reverse", "aim", "velocity"):
        delta[k] = 0.05 * ((p[k] - p["base"]) * sign).sum(1)
    change = (p["graph"] - p["base"]) * sign
    delta.update(
        attack=0.05 * change[:, :5].sum(1),
        defense=0.05 * change[:, 5:].sum(1),
        carry=0.05 * (change * z["carrier"][ix]).sum(1),
        direction=delta["graph"] - delta["neutral"],
        small=0.5 * delta["graph"],
        double=2 * delta["graph"],
    )
    np.savez(OUT / f"cedarroute-{s}-local.npz", r=r, **p, **{"step_" + k: v for k, v in delta.items()})
    for policy in ("clock", "review"):
        with np.load(OUT / f"birchblend-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            base = f["both"]
        with np.load(OUT / f"yarnflow-{s}-{policy}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            flow = f["relay_none"] @ LINK
        price = {"both": base, **{k: (v + base).clip(flow[:, 3], 1 - flow[:, 2]) for k, v in delta.items()}}
        bank = {k: metrics(frame.win.to_numpy(), v) for k, v in price.items()}
        tests = [("both", k) for k in delta] + [("neutral", "graph"), ("other", "graph"), ("reverse", "forward")]
        for name, mask in [("total", r >= 0), ("later", ~first), ("start", first)]:
            checks(rows, s, frame, name, bank, tests, mask, policy)


if __name__ == "__main__":
    z = read()
    d, h = development()[:2]
    result = solve(z, d, *inputs(d, h, z))
    rows = []
    for s in SPLITS:
        test(d, z, result[s], s, rows)
        print(s, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "cedarroute.csv", index=False, float_format="%.10f")
