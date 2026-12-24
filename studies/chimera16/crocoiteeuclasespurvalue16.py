"""Compare full marginalization against fixed event-rate transfers and earlier all-cause model."""

import numpy as np
import pandas as pd
from crocoiteeuclasequiverscore16 import compare
from crocoiteeuclaserelayweight16 import SPLITS, panel
from crocoiteeuclasespurdata16 import OUT
from crocoiteeuclasespurfield16 import relay, store


def read(tag, fn=store):
    with np.load(fn(tag)) as a:
        return dict(a)


def main():
    b, z, d, q, base, keep, site, plant = panel()
    n = read("grid", relay)
    f = read("roster", relay)
    src = q[n["i"]]
    r = n["r"]
    counts = f["live"].reshape(-1, 2, 5).sum(2)
    a = read("data")
    valid = a["state"] < 5

    y = b["win"][src]

    price = read("price")
    direct = read("direct")
    ctrl = read("control", relay)
    e = read("exchange", relay)
    rows = []
    for split in SPLITS:
        k = split + "_"
        static = ctrl[k + "staticPlus"]
        prior = static + ((e[k + "cue"][:, 1:] - e[k + "access"][:, 1:]) * ctrl[k + "price"]).sum(1)
        rate = direct[k + "killcue"]

        def correction(tag="cost", turn="sight", choice="view", k=k, rate=rate):
            return rate * (price[k + tag + turn + choice] - price[k + tag + "teammotion"])

        delta = correction()
        p = dict(
            static=static,
            prior=prior,
            route=direct[k + "winroute"],
            direct=direct[k + "winrich"],
            full=static + delta,
            carried=direct[k + "winroute"] + delta,
            blend=prior + 0.5 * (static + delta - prior),
            simple=static + correction("team"),
            rotate=static + correction("rotate"),
            line=static + correction("straight"),
            team=static + correction(turn="team"),
            range=static + correction(turn="range"),
            lag=static + correction(choice="lag"),
            swap=static + correction(choice="swap"),
            helper=static + correction(choice="support"),
            action=static + correction(choice="action"),
            noreply=static + rate * (price[k + "costnoneview"] - price[k + "costnonemotion"]),
        )
        for turn in ["sight", "team", "none"]:
            p["mix" + turn] = (1 - rate) * price[k + "costquiet"] + rate * price[k + "cost" + turn + "view"]
        p["carryprior"] = direct[k + "winroute"] + (prior - static)
        p["carryteam"] = direct[k + "winroute"] + correction(turn="team")
        p["carrysimple"] = direct[k + "winroute"] + correction("team")
        vals = {name: ((prob.clip(0, 1) - y) ** 2)[:, None] for name, prob in p.items()}
        tests = [("full", name) for name in p if name not in ["full", "carried", "blend", "mixteam", "mixnone"]] + [
            ("carried", "prior"),
            ("carried", "carryprior"),
            ("carried", "carryteam"),
            ("carried", "carrysimple"),
            ("carryprior", "prior"),
            ("carried", "route"),
            ("blend", "prior"),
            ("mixsight", "direct"),
            ("mixsight", "mixnone"),
            ("mixsight", "mixteam"),
        ]
        for scope, mask in dict(
            all=valid,
            equal=valid & (counts[:, 0] == counts[:, 1]),
            multi=valid & (counts.min(1) > 1),
            clutch=valid & (counts.min(1) == 1),
        ).items():
            compare(rows, d, r, mask, 0, scope, split, vals, tests, ["win"])
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasespurvalue.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
