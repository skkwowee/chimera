"""Integrate preplant forecasts over opening side, pair and same-killer trade."""

import numpy as np
import pandas as pd
from crocoiteeuclaseknellscore16 import score, units
from crocoiteeuclaseknellscore16 import store as knell
from crocoiteeuclasenorthnet16 import SPLITS, panel
from crocoiteeuclasenorthreplace16 import merit
from crocoiteeuclaseorbitgear16 import store as orbit
from crocoiteeuclasepivotevent16 import OUT, north, store


def combine(p, reply):
    a, b = np.split(p, 2, axis=1)
    x, y = np.split(p * reply, 2, axis=1)
    return np.c_[1 - p.sum(1), (a - x).sum(1), x.sum(1), (b - y).sum(1), y.sum(1)]


def laws(k, branch, net, trade):
    for name in ("roster", "stock", "race", "role", "hold", "cue"):
        event, ct, reply = branch[k + name][:, :3].T
        simple = np.c_[event * (1 - ct), event * ct]
        yield name, combine(simple, reply[:, None])
    event, ct, reply = branch[k + "role"][:, :3].T
    for name in ("distance", "path", "lane", "action", "wrong"):
        p = net[k + "kill_" + name].astype(float)
        yield name + "Raw", combine(p, trade[k + "range"])
        adjusted = p * event[:, None] / p.sum(1, keepdims=True).clip(1e-9)
        yield name + "Rate", combine(adjusted, trade[k + "range"])
        t, c = np.split(p, 2, axis=1)
        fixed = np.c_[
            t * (event * (1 - ct))[:, None] / t.sum(1, keepdims=True).clip(1e-9),
            c * (event * ct)[:, None] / c.sum(1, keepdims=True).clip(1e-9),
        ]
        if name == "path":
            for tag in ("base", "range", "route", "hand", "wrong"):
                yield "reply" + tag, combine(fixed, trade[k + tag])


def main():
    b, z, d, q, base, keep, site, plant = panel()
    ids, r = np.unique(z["r"][b["s"][q]], return_inverse=True)
    rows = []
    with (
        np.load(store("branch")) as branch,
        np.load(store("event")) as e,
        np.load(store("net")) as net,
        np.load(store("trade")) as trade,
        np.load(orbit("net")) as old,
        np.load(north("clock")) as c,
        np.load(merit("factor")) as m,
        np.load(knell("price")) as price,
    ):
        state = e["state"]
        valid = keep & (state >= 0) & (state < 5)
        target = np.eye(5)[state.clip(0, 4)]
        group = units(dict(r=ids), r, dict(plant=valid))
        allrows = units(dict(r=ids), r, dict(all=keep))
        kill = units(dict(r=ids), r, dict(kill=valid & (state > 0)))
        y = b["win"][q]
        for split in SPLITS:
            k = split + "_"
            lumen = (price[k + "joint"][q] * m[k + "full_law"]).sum(1)
            soon = c[k + "carry"][:, 1]
            ref = 1 - old[k + "role120"][:, 0]
            shift = {"direct": ((lumen - y) ** 2)[:, None]}
            cond = {"direct": ((ref - y) ** 2)[:, None]}
            probs = {}
            for name, law in laws(k, branch, net, trade):
                np.testing.assert_allclose(law[valid].sum(1), 1, atol=1e-6)
                diff = law - target
                probs[name] = np.c_[(diff**2).sum(1), diff[:, 0] ** 2, (diff[:, 2] + diff[:, 4]) ** 2]
                value = (law * branch[k + "role"][:, 4:]).sum(1)
                cond[name] = ((value - y) ** 2)[:, None]
                shift[name] = (((lumen + soon * (value - ref)).clip(0, 1) - y) ** 2)[:, None]
            for scoregroup, items, names, basekey in [
                (group, probs, ["state", "quiet", "trade"], "role"),
                (group, cond, ["conversion"], "direct"),
                (allrows, shift, ["winner"], "direct"),
            ]:
                score(rows, d, scoregroup, split, "bridge", items, names, basekey)
            actual = e["kill"].clip(0)
            v = e["tradeTick"] > 0
            estimates = {
                tag: ((trade[k + tag][np.arange(len(v)), actual] - v) ** 2)[:, None]
                for tag in ("base", "range", "route", "hand", "wrong")
            }
            estimates["team"] = ((branch[k + "role"][:, 2] - v) ** 2)[:, None]
            score(rows, d, kill, split, "reply", estimates, ["trade"], "range")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasepivotvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
