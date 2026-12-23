"""Separate conditional diagnostic, prospective order and train-only outcome pricing."""

import numpy as np
import pandas as pd
from crocoiteeuclaseopalinelaw16 import path as old
from crocoiteeuclaseopalinerace16 import GALE, OUT, TAIL, events, losses, score, shift, table, truth, units
from crocoiteeuclasepearlnet16 import MODES, SPLITS, load, path


def predictions(f, h, k):
    ref = h[k + "adjust_order"][:, -1]
    out = {"reference": ref, "basic": h[k + "base_order"][:, -1]}
    for mode in (*MODES, "timed_fine", "project_fine"):
        v = f[k + mode]
        np.testing.assert_allclose(v[:, 0], ref[:, 0], atol=1e-7)
        out[mode] = v
        out["mix_" + mode] = 0.5 * (ref + v)
    return out


def main():
    b, z, d, _ = load()
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    label, _, valid = truth(b)
    obs = np.eye(11)[label]
    target = events(np.repeat(obs[:, None], 4, axis=1))[:, 0]
    plan = units(dict(r=ids), r, dict(all=valid))
    rows = []
    cal = []
    with (
        np.load(path("law")) as f,
        np.load(old("hybrid")) as h,
        np.load(path("data")) as a,
        np.load(TAIL) as tail,
        np.load(GALE) as g,
    ):
        hit = a["hit"]
        diagnostic = units(dict(r=ids), r[hit], dict(given=hit >= 0))
        actual = obs[hit]
        y = np.c_[actual[:, 1:3].sum(1), actual[:, 3:].reshape(-1, 2, 4).sum(1)]
        for split in SPLITS:
            k = split + "_"
            v = table(b, split, label, valid)
            pred = predictions(f, h, k)
            base = (v * pred["reference"]).sum(1)
            anchor = tail[k + "finish"]
            costs = {}
            conditional = {}
            for name, p in pred.items():
                ev = events(np.repeat(p[:, None], 4, axis=1))[:, 0]
                pr = (v * p).sum(1)
                win = shift(anchor, pr, base, 1)
                costs[name] = np.c_[
                    ((p - obs) ** 2).sum(1),
                    -np.log((p * obs).sum(1).clip(1e-12)),
                    (ev[:, 1:] - target[:, 1:]) ** 2,
                    losses(b["win"], pr),
                    losses(b["win"], win),
                ]
                if name in MODES:
                    diag = f[k + name + "_diag"]
                    conditional[name] = np.c_[
                        ((diag - y) ** 2).sum(1), -np.log((diag * y).sum(1).clip(1e-12)), (diag[:, 1] - y[:, 1]) ** 2
                    ]
                reduced = plan["all"][1](
                    np.c_[ev[:, 2], target[:, 2], (b["win"] - pr) ** 2, (b["win"] - g[k + "spread_direct"]) ** 2]
                ).mean(0)
                cal.append(
                    dict(
                        split=split,
                        model=name,
                        trade=reduced[0],
                        observed=reduced[1],
                        price=reduced[2],
                        direct=reduced[3],
                        zeros=((p * obs).sum(1)[valid] == 0).sum(),
                    )
                )
            for ref in ("reference", "project", "mix_project"):
                score(
                    rows,
                    d,
                    plan,
                    split,
                    "law",
                    costs,
                    ["joint", "log", "second", "trade", "streak", "both", "price", "price_log", "win", "win_log"],
                    ref,
                )
            score(rows, d, diagnostic, split, "law", conditional, ["joint", "log", "trade"], "project")
            print(split)
    for stem, x in dict(score=rows, cal=cal).items():
        pd.DataFrame(x).to_csv(OUT / ("crocoiteeuclasepearl" + stem + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
