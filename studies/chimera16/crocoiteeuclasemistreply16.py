"""Separate the live reply forecast from a conditional outcome diagnostic."""

import numpy as np
import pandas as pd
from crocoiteeuclasemistchain16 import DATA, FILE, OUT, SPLITS, load
from crocoiteeuclasemistnet16 import FILE as DIRECT
from crocoiteeuclasemistscore16 import canonical, first, losses, score, units


def main():
    b, z, d, _ = load()
    rows = []
    calls = []
    ids, r = np.unique(z["r"][b["s"]], return_inverse=True)
    t = z["t"][b["s"]]
    clean = canonical(r, t)
    with np.load(DATA) as a, np.load(FILE) as f, np.load(DIRECT) as direct:
        q, p = a["q"], a["p"]
        y = b["y"][q, p] & (a["lag"] <= 64)[:, None]
        obs = y.any(1)
        reply = a["reply"].astype(float)
        eligible = a["base"][:, 7] > 0
        groups = units(
            dict(r=ids), r[q], dict(all=q >= 0, canonical=clean[q], eligible=eligible, aimed=a["view"][:, 0] >= 0.25)
        )
        diagnostic = units(dict(r=ids), r[q], dict(observed=obs & eligible))
        for split in SPLITS:
            k = split + "_"
            killer = {name: f[k + name + "_killer"] for name in ("base", "cue", "full")}
            cond = {name: f[k + name + "_conditional"] for name in ("base", "cue", "full", "prior", "wrong")}
            branch = {name: (killer["full"] * v).sum(1) for name, v in cond.items()}
            branch["direct"] = direct[k + "reply_full"]
            branch["direct_support"] = direct[k + "reply_support"]
            branch["pure"] = (killer["base"] * cond["base"]).sum(1)
            branch["jointcue"] = (killer["cue"] * cond["cue"]).sum(1)
            oracle = {name: (y * v).sum(1) for name, v in cond.items()}
            early = {name: v.sum(1) for name, v in killer.items()}
            early["direct"] = direct[k + "early_full"]
            for key, values, label, plan in [
                ("early", early, obs.astype(float), groups),
                ("reply", branch, reply, groups),
                ("conditional", oracle, reply, diagnostic),
            ]:
                cost = {name: losses(label, v) for name, v in values.items()}
                score(rows, d, plan, split, key, cost, ["brier", "log"], "full")

            def joint(x):
                prob = np.c_[x, 1 - x.sum(1)]
                label = np.c_[y, ~obs]
                return np.c_[((prob - label) ** 2).sum(1), -np.log((prob * label).sum(1).clip(1e-12))]

            score(
                rows,
                d,
                groups,
                split,
                "identity",
                {name: joint(x) for name, x in killer.items()},
                ["joint", "log"],
                "full",
            )
            for name, v in branch.items():
                for cut in (0.01, 0.025, 0.05, 0.1):
                    ix = first(r[q], t[q], v >= cut, v)
                    if not len(ix):
                        continue
                    hit = ix[reply[ix] > 0]
                    calls.append(
                        dict(
                            split=split,
                            model=name,
                            cut=cut,
                            total=len(ids),
                            flags=len(ix),
                            forecast=v[ix].mean(),
                            hits=len(hit),
                            false=len(ix) - len(hit),
                            deaths=obs[ix].sum(),
                            lead_to_first_ms=np.median(a["lag"][hit]) * 1000 / 64 if len(hit) else np.nan,
                        )
                    )
                    if split == "strict" and name == "full" and cut == 0.025:
                        for u in (hit, ix[reply[ix] == 0]):
                            for h in u[:2]:
                                print(ids[r[q[h]]], t[q[h]], p[h], v[h], a["lag"][h], reply[h])
            print(split)
    for name, table in dict(reply=rows, alarms=calls).items():
        pd.DataFrame(table).to_csv(OUT / ("crocoiteeuclasemist" + name + ".csv"), index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
