"""Out-of-fold turns and directed hurt following source reports, conditioned on cover."""

import numpy as np
import pandas as pd
from crocoiteeuclasecleatcount16 import OUT, data, folds, read, relay, store
from crocoiteeuclasequiverscore16 import compare


def masks(n, count):
    age = n["age"]
    return dict(
        all=age > 0,
        first=age == 32,
        equal=count[:, 0] == count[:, 1],
        multi=count.min(1) > 1,
        early=age <= 320,
        mid=(age > 320) & (age <= 960),
        late=age > 960,
    )


def main():
    b, d, src, n, f, a, count, route = data()
    r = n["r"]

    rows = []

    p = read("pair", relay)
    s = read("cue", store)
    response = read("response", store)
    ix = response["ix"]
    i = p["i"][ix]
    held = p["held"][ix]
    active = p["multi"][ix]
    report = s["report"][ix].any(1)
    old = s["report"][ix, 0].any(1)
    close = s["now"][ix] >= 1 / 3
    step, shot, own, ally = report.T
    enemy = p["fire"][ix]
    for k, _, _ in folds(b, src):
        for endpoint, h in [("turn", 64), ("hit", 128)]:
            hit = p[endpoint][ix] <= h
            names = ["base", "real", "wrong"]
            tests = [("real", "base"), ("real", "wrong")]
            if endpoint == "turn":
                names += ["early", "late", "shot", "step"]
                tests += [("real", "shot"), ("real", "step"), ("late", "early"), ("real", "late")]
            vals = {tag: ((response[k + tag + endpoint] - hit) ** 2)[:, None] for tag in names}
            masks = dict(
                all=held | ~held,
                held=held,
                active=active,
                step=step & ~enemy,
                shot=enemy,
                ally=ally,
                early=old,
                closing=old & close,
                hold=old & ~close,
                covered=p["covered"][ix],
                free=~p["covered"][ix],
            )
            for scope, mask in masks.items():
                if len(np.unique(r[i[mask]])) < 15:
                    continue
                compare(rows, d, r[i], mask, 0, scope, k[:-1], vals, tests, [endpoint])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecleatturn.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
