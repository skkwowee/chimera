"""Route geometry through every development preplant pause at Oak focus.

Oak selects the nearer radar site by carrier route or T concentration
if dropped. For all ten living slots, sample the last two seconds at
half-second spacing. Reuse Pine's wall and altitude filtered graph,
with ground-truth checks against radargrid for unfiltered distances.
Static occlusion refers only to a mesh ray, not a player's perception.
For each step project actual displacement onto the local direction
toward the third successor to the site, evaluated at step start.

Private x and lag arrays have 18 columns each, dead slots zero. Current
x ends at cutoff, lag one second earlier holding site and roster fixed.
0:5 straight-line distance, proximity and its square, height gap and
ray blockage. 5:11 detour, snap obstruction, error, invalid filtered
snap flag and filtered route length and proximity. 11:14 direct closing
speeds and interaction with proximity. 14:17 projection in the last
second and half second and interaction with filtered proximity. 17 is
horizontal alignment of current heading to that navigation direction.

CPU logistic scores use Oak's live players >650 route units away and
known spatial outcomes. Target is alive and inside 650 of the same site
five seconds later in still-unplanted play. Plants, deaths and endings
are failures. Continuing is retrospective and cannot be an input.
One random eligible player per side and pause for training. Evaluate
all held players with strict team, map and event exclusions. Series,
round, then player-clock weights and fixed-score series bootstrap.
First means first eligible pause per round and side. Alerts select one
player per side on the first crossing. This is an occupancy study.

Base uses Oak instantaneous state, spacing, movement, cues, time and
range. Static appends columns 0:11, heading adds 17 too. Radial adds
11:14 to heading, projected adds 14:17 to heading, full uses all.
Lag and wrong replace the entire new block with prior or cyclic living
teammate values. Time and other replace only columns 11:18, delay and
fake only 14:17. The singleton case keeps its own teammate assignment.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from commitstrict16 import compare
from gapfresh16 import rotate
from havenbomb16 import logistic
from history16 import OUT, development
from leanwarn16 import first
from order16 import weights
from pineroute16 import estimate

FILE = OUT / "quayroute-local.npz"


def load():
    with np.load(OUT / "oakgrid-local.npz") as f:
        return {
            k: f[k]
            for k in (
                "r",
                "live",
                "focus",
                "near",
                "carrier",
                "aux",
                "known",
                "site",
                "target",
                "strict_train",
                "strict_test",
            )
        }


def build(d, h, z):
    r = z["r"]
    live = z["live"]
    focus = z["focus"]
    if FILE.exists():
        with np.load(FILE) as f:
            for key in ("r", "live", "focus"):
                np.testing.assert_array_equal(z[key], f[key])
            return f["x"], f["lag"]
    a, j = np.where(live)
    n = len(a)
    poses = h[r[a, None], np.arange(-5, 0), j[:, None]]
    pos = poses[:, :, :3]
    assert (poses[:, :, 5] > 0).all()
    settings = json.loads((Path.home() / ".awpy/maps/map-data.json").read_text())
    features = {}
    for m, ids in d.iloc[r[a]].groupby("map").indices.items():
        for step in range(0, len(ids), 24000):
            ix = ids[step : step + 24000]
            state = estimate(m, pos[ix].reshape(-1, 3), np.repeat(focus[a[ix]], 5), settings["de_" + m])
            for key, val in state.items():
                if key not in features:
                    features[key] = np.empty((n, 5, *val.shape[1:]), "f")
                features[key][ix] = val.reshape(len(ix), 5, *val.shape[1:])
        print(m, len(ids), flush=True)
    with np.load(OUT / "radargrid-local.npz") as f:
        grid = f["dist"][r[a], focus[a], :, j]
        np.testing.assert_allclose(features["direct"], grid[:, :, 1], atol=0.01)
        np.testing.assert_allclose(features["nav"], grid[:, :, 0], atol=0.01)
    move = np.diff(pos, axis=1)
    step = (features["direction"][:, :-1] * move).sum(2).clip(-130, 130) / 130

    def encode(end):
        near = features["direct"][:, end]
        path = features["nav"][:, end]
        clear = features["open"][:, end]
        height = features["height"][:, end]
        front = np.deg2rad(poses[:, end, 3])
        axis = features["direction"][:, end]
        direct = (features["direct"][:, end - 2] - near).clip(-260, 260) / 260
        toward = step[:, end - 2 : end].mean(1)
        contact = np.exp(-near / 650)
        vals = np.column_stack(
            [
                near / 1500,
                contact,
                contact**2,
                height / 250,
                features["blocked"][:, end],
                (path - near) / 1500,
                features["occluded"][:, end],
                features["snap"][:, end] / 150,
                features["masked"][:, end],
                clear / 1800,
                np.exp(-clear / 650),
                direct,
                direct * contact,
                (features["direct"][:, end - 1] - near).clip(-130, 130) / 130,
                toward,
                step[:, end - 1],
                toward * np.exp(-clear / 650),
                np.cos(front) * axis[:, 0] + np.sin(front) * axis[:, 1],
            ]
        )
        out = np.zeros((*live.shape, 18), "f")
        out[a, j] = vals.clip(-4, 4)
        assert np.isfinite(out).all()
        return out

    x, lag = encode(4), encode(2)
    tmp = OUT / "quayroute-temp-local.npz"
    np.savez(tmp, r=r, x=x, lag=lag, live=live, focus=focus)
    tmp.replace(FILE)
    return x, lag


def fit(d, z, x, lag):
    with np.load(OUT / "oakgrid-local.npz") as f:
        baseline = np.concatenate([f[k] for k in ("base", "crowd", "move", "action")], axis=-1)
    r = z["r"]
    candidate = z["live"] & (z["near"] > 650) & z["known"][:, None]
    u, j = np.where(candidate)
    peer = rotate(z["live"])[u, j]
    y = z["aux"][u, j, 0].astype(float)
    near = z["near"][u, j]
    dist = (near - 650) / 650
    zero = baseline[u, j]
    base = np.c_[zero, dist.clip(0, 2), np.exp(-dist), np.exp(-2 * dist), d.seconds.to_numpy()[r[u]] / 100]
    now = x[u, j]
    old = lag[u, j]
    swap = x[u, peer]
    features = dict(
        projected=np.c_[base, now[:, :11], now[:, 14:]],
        radial=np.c_[base, now[:, :14], now[:, 17]],
        heading=np.c_[base, now[:, :11], now[:, 17]],
        fake=np.c_[base, now[:, :14], swap[:, 14:17], now[:, 17]],
        delay=np.c_[base, now[:, :14], old[:, 14:17], now[:, 17]],
        base=base,
        static=np.c_[base, now[:, :11]],
        full=np.c_[base, now],
        lag=np.c_[base, old],
        wrong=np.c_[base, swap],
        time=np.c_[base, now[:, :11], old[:, 11:]],
        other=np.c_[base, now[:, :11], swap[:, 11:]],
    )
    prob = {k: np.full(len(u), np.nan) for k in features}
    # One random eligible player per side per training pause, same draw across
    # all models and folds. Never thin held players.
    draw = np.random.default_rng(1629).uniform(size=candidate.shape)
    chosen = np.where(candidate, draw, -1).reshape(len(r), 2, 5).argmax(2)
    train = chosen[u, j // 5] == j % 5
    frame = d.iloc[r].reset_index(drop=True)
    team = frame.pair.str.split("|", regex=False)
    for n, (a, b) in enumerate(zip(z["strict_train"], z["strict_test"], strict=True)):
        if not b.any():
            continue
        assert set(team[a].explode()).isdisjoint(team[b].explode())
        for k in ("event", "map"):
            assert set(frame[k][a]).isdisjoint(frame[k][b])
        tr = np.flatnonzero(train & a[u])
        te = np.flatnonzero(b[u])
        if not len(te):
            continue
        for key, M in features.items():
            prob[key][te] = logistic(M[tr], y[tr, None], M[te]).ravel()
        if n % 20 == 0:
            print("fold", n, flush=True)
    assert all(np.isfinite(p).all() for p in prob.values())
    return frame.iloc[u].reset_index(drop=True), u, j, y, prob


def report(d, z, x, frame, u, j, y, p):
    rows = []
    nu = frame["map"].to_numpy() == "nuke"
    clock = frame.seconds.to_numpy()
    group = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[z["r"][u]]
    high = x[u, j, 3] >= 140 / 250
    contested = x[u, j, 4] > 0
    for side, m in [("T", j < 5), ("CT", j >= 5)]:
        orig = first(m, group, clock)
        for label, mask in [
            ("all", m),
            ("first", m & np.isin(u, u[orig])),
            ("nuke", m & nu),
            ("rest", m & ~nu),
            ("high", m & high),
            ("blocked", m & contested),
            ("carrier", m & z["carrier"][u, j]),
            ("continuing", m & (z["site"][u] < 4)),
            ("multiple", m & (rotate(z["live"])[u, j] != j)),
        ]:
            ids = np.flatnonzero(mask)
            if not len(ids):
                continue
            f = frame.iloc[ids].reset_index(drop=True)
            wt = weights(f)
            obs = y[ids]
            for baseline, key in [
                ("base", "static"),
                ("base", "full"),
                ("static", "full"),
                ("lag", "full"),
                ("wrong", "full"),
                ("time", "full"),
                ("other", "full"),
                ("heading", "full"),
                ("radial", "full"),
                ("fake", "full"),
                ("delay", "full"),
                ("projected", "full"),
            ]:
                old = (p[baseline][ids] - obs) ** 2
                now = (p[key][ids] - obs) ** 2
                ci = compare(f, old - now, wt)
                rows.append(
                    dict(
                        side=side,
                        group=label,
                        n=len(ids),
                        positive=obs.sum(),
                        mean=wt @ p[key][ids],
                        rate=wt @ obs,
                        base=baseline,
                        model=key,
                        start=wt @ old,
                        brier=wt @ now,
                        gain=wt @ (old - now),
                        low=ci["series_low"],
                        high=ci["series_high"],
                        series=ci["series_n"],
                        up=ci["series_up"],
                    )
                )
        for key in ("base", "static", "full"):
            rank = np.lexsort((j, -p[key], u))
            rank = rank[m[rank]]
            top = rank[np.unique(u[rank], return_index=True)[1]]
            for cut in (0.2, 0.4, 0.6):
                ids = first(np.isin(np.arange(len(u)), top) & (p[key] >= cut), group, clock)
                if not len(ids):
                    continue
                rows.append(
                    dict(
                        side=side,
                        group="alert",
                        n=len(ids),
                        positive=y[ids].sum(),
                        rate=y[ids].mean(),
                        mean=p[key][ids].mean(),
                        threshold=cut,
                        model=key,
                    )
                )
                if key == "full" and cut == 0.4:
                    for hit in (True, False):
                        who = ids[y[ids] == hit]
                        if not len(who):
                            continue
                        q = who[(p["full"][who] - p["base"][who]).argmax()]
                        print(
                            side,
                            hit,
                            frame.iloc[q][["series", "demo", "round", "seconds"]].to_dict(),
                            j[q],
                            z["focus"][u[q]],
                            p["base"][q],
                            p["full"][q],
                            flush=True,
                        )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "quayroute.csv", index=False, float_format="%.9f")
    print(
        df.loc[
            df.group.isin(["all"]),
            ["side", "group", "n", "positive", "base", "model", "start", "brier", "gain", "low", "high"],
        ]
        .round(6)
        .to_string(index=False)
    )


def main():
    d, h = development()[:2]
    z = load()
    x, lag = build(d, h, z)
    frame, u, j, y, p = fit(d, z, x, lag)
    report(d, z, x, frame, u, j, y, p)


if __name__ == "__main__":
    main()
