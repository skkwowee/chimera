"""Round-weighted support timing and source attribution."""

import numpy as np
import pandas as pd
from crocoiteeuclaseclocknet16 import FILE, MODES, PAIRS, development, sample
from crocoiteeuclasepeelcompare16 import FILE as OLD
from crocoiteeuclasepeelcompare16 import OUT, PAIR, forecasts, score, units
from crocoiteeuclasepeeltiming16 import limited

SPLITS = ("strict", "teams", "maps")


def base(f, old, p, a, split):
    key = split + "_"
    pred = forecasts(a, p, old, key)
    full = pred["full"]
    first = full[:, :, 2]
    pp = {k: f[key + k].reshape(len(first), 5, 2, -1)[:, :, :, 0] for k in MODES}
    pp["subtract"] = np.stack([first, (full[:, :, 0] - first).clip(0)], 2)
    pp["flat"] = np.repeat(pred["mix"][:, :, :1] * 0.5, 2, axis=2)
    pp["zero"] = first[:, :, None] * np.zeros(2)
    pp["blend"] = (pp["joint"] + pp["hazard"]) * 0.5
    return pp


def loss(x, y):
    mass = x.sum(1)
    label = y.sum(1)
    total = mass.sum(1).clip(0, 1)
    truth = label.sum(1)
    any_loss = (total - truth) ** 2
    return np.c_[
        (mass - label) ** 2,
        any_loss,
        ((x - y) ** 2).sum((1, 2)) + any_loss,
        ((x[:, :, 1] - y[:, :, 1]) ** 2).sum(1) + (mass[:, 1] - label[:, 1]) ** 2,
    ]


def groups(a, z):
    q = a["q"]
    seen = a["support"][:, :, 0].any(1)
    return units(dict(r=z["r"][a["s"]]), q, dict(all=q >= 0, hidden=~seen, limited=limited(a), later=a["j"] > 0))


def evaluate(rows, d, plan, split, pp, y, ref, panel="clock"):
    costs = {k: loss(v, y) for k, v in pp.items()}
    score(rows, d, plan, split, panel, costs, ["early", "late", "any", "joint", "named_late"], ref)


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as f, np.load(PAIRS) as a, np.load(PAIR) as p, np.load(OLD) as old:
        y = f["y"]
        plan = groups(a, z)
        for split in SPLITS:
            key = split + "_"
            pp = base(f, old, p, a, split)
            evaluate(rows, d, plan, split, pp, y[:, :, :, 0], "joint")
            aux = {
                k: ((f[key + k].sum((1, 2)) - y.sum((1, 2))) ** 2)[:, 1:]
                for k in ("joint", "wrong", "freeze", "solo", "stale")
            }
            aux["previous"] = (old[key + "full"].sum(1)[:, [1, 6, 5, 7]] - y.sum((1, 2))[:, 1:5]) ** 2
            score(
                rows,
                d,
                {"all": plan["all"]},
                split,
                "aux",
                {k: v[:, :4] for k, v in aux.items()},
                ["remove", "survive_hit", "trade", "before_self"],
                "joint",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseclockscore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
