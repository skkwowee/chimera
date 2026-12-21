"""Development response forecasts after a nonlethal allied gun injury.

Reuse Yarn's 8-tick landmarks, through-pause, team-shareable covariates
and eligibility. Subsequent observations affect labels only. Never feed
enemy identity, actual future shots or sample length to a model. The
shot clock has 16 eight-tick bins plus no qualifying shot. A shot must
precede personal gun damage or death. Forecast a competing five-way
response and whether the observer survives the next two seconds and
wins the round. The horizon ends early at round end.

Response categories in priority order are a trade of the ally's killer,
a different kill of the original attacker, return gun damage to that
attacker before being hurt or dying, taking gun damage before shooting,
and all other outcomes. Kills can be by any weapon and must occur after
the pause. Trades require the injured ally to have been killed by that
attacker, preceding the return kill by 1..128 ticks. A trade may respond
to a death before the pause. Direct binary tasks also score overlapping
outcomes such as hitting back while the teammate still lives.
"""

import numpy as np
from history16 import OUT, load_forecasts
from islegrid16 import SPLITS
from volleyfirst16 import folds
from yarnview16 import arrays, labels, records

FILE = OUT / "zephyrgrid-local.npz"
TASKS = ("first", "instant", "soon", "slow", "counter", "cover", "kill", "trade", "death", "win", "support", "caught")


def main():
    data = records()
    d = data[0]
    t, u, x, spec = arrays(*data)
    signals = data[7]
    r = t["r"]
    age = t["age"]
    with np.load(OUT / "yarnview-local.npz") as f:
        for name in ("r", "e", "i", "j", "k", "age", "clock"):
            np.testing.assert_array_equal(t[name], f[name])
    y = labels(t, u)
    when = np.where(y["first"], (u["fire"] - age - 1) // 8, 16)
    at = np.searchsorted(signals["ep"], t["e"])
    np.testing.assert_array_equal(signals["ep"][at], t["e"])
    kill = (u["assist_kill"] > age) & (u["assist_kill"] <= age + 128)
    lag = u["assist_kill"] - u["ally_dead"]
    trade = kill & signals["enemy_kill"][at] & (lag > 0) & (lag <= 128)
    response = np.select([trade, kill, y["counter"], y["caught"]], [4, 3, 2, 1], default=0)
    win = d.win.to_numpy()[r] == (t["i"] < 5)
    death = y["death_risk"]
    end = death.astype(int) * 2 + win
    y.update(kill=kill, trade=trade, win=win, death=death)
    assert (when >= 0).all() and (when <= 16).all()
    assert np.array_equal(response >= 3, kill)
    assert np.isfinite(x).all()
    z = dict(
        r=r,
        e=t["e"],
        i=t["i"],
        age=age,
        x=x.astype("f"),
        clock=when,
        response=response,
        end=end,
        seen=t["seen"],
        group=d.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r],
        tasks=np.column_stack([y[j] for j in TASKS]).astype("f"),
    )
    z.update({"use_" + k: v for k, v in spec.items()})
    # All people and updates in a single demo use the same split.
    demo = d.groupby(["series", "demo"]).ngroup().to_numpy()[r]
    _, idx, code = np.unique(demo, return_index=True, return_inverse=True)
    z["demo"] = code
    n = len(load_forecasts()[0])
    for s in SPLITS:
        # Each match is wholly in the core or the extra collection.
        np.testing.assert_array_equal(r[idx][code] < n, r < n)
        mask, parts = folds(d, r[idx], n, s)
        train, test = map(np.stack, zip(*parts, strict=True))
        np.testing.assert_array_equal(test.sum(0), mask)
        assert not (train & test).any()
        z[s + "_train"], z[s + "_test"] = train, test
        print(s, len(train), mask[code].sum())
    print(x.shape, z["tasks"].sum(0), np.bincount(response))
    np.savez(FILE, **z)


if __name__ == "__main__":
    main()
