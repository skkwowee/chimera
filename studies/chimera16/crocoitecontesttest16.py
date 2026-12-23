"""Test compact player-risk summaries against all-feature and fixed
dependence models. First trade alerts are chronological within each round."""

import numpy as np
import pandas as pd
from crocoitecontestpool16 import FILE, development, g, read, sample
from crocoitecontestscore16 import JOINT, OUT, cells, first, group, margin, score
from crocoitecontestvalue16 import context, integrate


def main():
    a = read()
    z = sample()
    d = development()[0]
    s, h, u, i, path = [a[k] for k in ("s", "h", "u", "i", "path")]
    base, pressure, y, plan = context(z, d, s, h, u)
    truth = np.eye(4)[a["cell"]]
    target = np.eye(11)[a["margin"]]
    trade = (path == 4) | (path == 6)
    rows = []
    with np.load(FILE) as f, np.load(JOINT) as j:
        for k in ("s", "h", "u", "i"):
            np.testing.assert_array_equal(a[k], f[k])
        for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            prefix = split + "_"
            bank = {k.removeprefix(prefix): f[k].astype(float) for k in f.files if k.startswith(prefix)}
            direct, board = integrate(pressure, y, (tr[:, s], te[:, s]), a["margin"], 11)
            count = j[prefix + "coupled"].astype(float)
            states = {"coupled": group(count), "wide": cells(a[prefix + "full"])}
            marg = {"coupled": margin(count), "wide": a[prefix + "full"][:, 12:23]}
            win = {"pressure": direct, "neural": bank["full"][:, -1]}
            loss = {}
            for name, p in bank.items():
                states[name] = cells(p)
                if name != "direct":
                    marg[name] = p[:, 8:19]
                prob = p[:, 4] + p[:, 6]
                loss[name] = np.c_[((p[:, :8] - np.eye(8)[path]) ** 2).sum(1), (prob - trade) ** 2]
                for cut in (0.15, 0.2, 0.25, 0.3):
                    picks = first(a, z, prob, cut, s >= 0)
                    if not len(picks):
                        continue
                    hits = picks[trade[picks]]
                    rows.append(
                        dict(
                            panel="first",
                            scope="all",
                            split=split,
                            design=name,
                            n=len(picks),
                            cut=cut,
                            forecast=prob[picks].mean(),
                            hits=len(hits),
                            lead=np.median(a["first"][hits]) if len(hits) else np.nan,
                            reply=np.median(a["reply"][hits]) if len(hits) else np.nan,
                            long=(a["first"][hits] >= 16).sum(),
                            both=(a["cell"][picks] == 3).sum(),
                        )
                    )
            score(rows, d, plan, split, "paths", loss, ["path", "trade"], "full")
            for pred in (states, marg):
                pred["mean"] = (pred["full"] + pred["coupled"]) / 2
            score(
                rows,
                d,
                plan,
                split,
                "state",
                {k: np.c_[((p - truth) ** 2).sum(1), (p[:, 3] - truth[:, 3]) ** 2] for k, p in states.items()},
                ["cell", "both"],
                "full",
            )
            score(
                rows,
                d,
                plan,
                split,
                "margin",
                {k: np.c_[((p - target) ** 2).sum(1), ((p - target).cumsum(1) ** 2).sum(1)] for k, p in marg.items()},
                ["margin", "rank"],
                "full",
            )
            win.update({k: (p * board).sum(1) for k, p in marg.items()})
            score(
                rows, d, plan, split, "round", {k: ((p - y) ** 2)[:, None] for k, p in win.items()}, ["win"], "pressure"
            )
            print(split, flush=True)
    pd.DataFrame(rows).to_csv(OUT / "crocoitecontesttest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
