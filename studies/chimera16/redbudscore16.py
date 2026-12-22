"""Redbud. Spectator development forecasts. Fixed primary is strict
trade Brier after a quiet second, averaged over living players per
clock then over all clocks. Forecasts always use pause information.
Joint Brier sums 61 states. Standalone, parallel and chain predictions
use the same trained network. Intervals resample whole series with fixed
forecasts. Heading vs flat changes only the path weighting plus uses
the same inputs as the corresponding Quince variants. All contrasts
except Full vs No_help on trade are exploratory.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development
from irokobank16 import BANK
from quincebank16 import FILE
from quincenet16 import path as prior
from quincescore16 import laws, truth
from redbudnet16 import MAIN, SPLITS, TEST, path
from rotateroute16 import bootstrap


def enrich(v, live, lo):
    w = laws(v, live)
    joint = v[..., lo : lo + 60].reshape(*live.shape, 10, 6)
    mass = joint.sum(-2)
    p = joint.sum((-1, -2))
    out = joint[..., :5, :].sum(-2)
    inc = mass - out
    w.update(
        trade=mass[..., 4:].sum(2),
        own=mass[..., 4],
        foe=mass[..., 5],
        held=out[..., 0] + out[..., 2],
        lost=inc[..., [1, 3, 4, 5]].sum(2),
        clean=mass[..., [1, 3, 4, 5]].sum(2) + (v[..., 0] - p).clip(min=0) * v[..., 56],
        joint=v[..., lo : lo + 60],
    )
    return w


def score(d, t, u, s, rows):
    r = t["r"]
    live = t["live"]
    y = truth(t, u)
    y["own"] = u["end"] == 4
    y["foe"] = u["end"] == 5
    event = u["contact"] < 10
    label = 6 * u["contact"] + u["end"]
    loss = {}

    def add(key, p):
        cost = {}
        for goal in (
            "trade",
            "held",
            "lost",
            "reply",
            "contact",
            "clean",
            "death",
            "win",
            "own",
            "foe",
            "named",
            "joint",
        ):
            if goal not in p:
                continue
            v = p[goal]
            if goal == "joint":
                mass = v.sum(2)
                hit = np.take_along_axis(v, label.clip(max=59)[..., None], axis=2)[..., 0]
                err = (v * v).sum(2) - 2 * hit * event + event + (mass - event) ** 2
            else:
                z = y[goal]
                err = (v - z) ** 2
                if goal == "named":
                    err = err.sum(2)
            if goal in ("trade", "contact", "clean", "held", "lost"):
                a = v[live]
                obs = z[live]
                bins = np.bincount((a * 20).astype(int).clip(0, 19), a - obs)
                rows.append(
                    dict(
                        split=s,
                        scope="cal",
                        task=goal,
                        model=key,
                        n=len(a),
                        forecast=a.mean(),
                        rate=obs.mean(),
                        ece=abs(bins).sum() / len(a),
                    )
                )
            if err.ndim == 2:
                err = (err * live).sum(1) / live.sum(1)
            cost[goal] = err
        loss[key] = cost

    def load(src):
        with np.load(src) as f:
            np.testing.assert_array_equal(r, f["r"])
            return f["pred"].astype(float)

    for key in MAIN + (TEST if s == "strict" else ()):
        v = load(path(s, key))
        add(key, enrich(v, live, 68))
        if key == "full":
            add("parallel", enrich(v, live, 128))
            add("direct", laws(v, live, True))
    add("quince", laws(load(prior(s, "flat")), live))
    boot = bootstrap(d, r)
    pairs = [("full", ref) for ref in loss if ref != "full"] + [("heading", "flat"), ("no_help", "heading")]
    for key, ref in pairs:
        for goal, a in loss[ref].items():
            if goal not in loss[key]:
                continue
            if ref == "parallel" and goal not in ("trade", "held", "lost", "clean", "own", "foe", "joint"):
                continue
            b = loss[key][goal]
            rows.append(
                dict(
                    split=s,
                    scope="all",
                    model=key,
                    ref=ref,
                    task=goal,
                    n=len(a),
                    base=a.mean(),
                    score=b.mean(),
                    **boot(a - b),
                )
            )


def main():
    d = development()[0]
    with np.load(BANK) as f:
        t = {k: f[k] for k in ("r", "live", "won")}
    with np.load(FILE) as f:
        u = dict(f)
    np.testing.assert_array_equal(t["r"], u["r"])
    rows = []
    for s in SPLITS:
        score(d, t, u, s, rows)
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "redbudscore.csv", index=False, float_format="%.9f")
    print(df.query("model=='full' and task=='trade' and ref=='no_help'").dropna(axis=1).to_string(index=False))


if __name__ == "__main__":
    main()
