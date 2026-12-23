"""Evaluate movement-survival factorization on the same player and side outcomes."""

import numpy as np
import pandas as pd
from crocoitebondscore16 import OUT, score, units
from crocoiteeuclasejointlaw16 import FILE, NET, TEAM, events, forecasts
from crocoiteeuclasejointmix16 import FILE as MIX
from crocoiteeuclasejointmix16 import MOVE, probabilities
from crocoiteeuclasejointteam16 import NAMES, development, sample


def main():
    z = sample()
    d = development()[0]
    rows = []
    with np.load(NET) as a, np.load(MOVE) as b, np.load(FILE) as law, np.load(MIX) as mix, np.load(TEAM) as team:
        meta = dict(r=z["r"][a["s"]])
        q = a["q"][a["k"]]
        person = units(meta, q, dict(all=q >= 0, inside=a["near"][:, 0], outside=~a["near"][:, 0]))
        y = team["y"][:, :9]
        j = np.repeat(a["q"], 4)
        panel = units(meta, j, dict(all=j >= 0, contested=team["before"][:, 4]))
        for split in ("strict", "teams", "maps"):
            key = split + "_"
            pp = {k: v[0] for k, v in probabilities(a, b, split).items()}
            for k, (p, h) in forecasts(a, split).items():
                if k in ("flip", "level", "solo", "average"):
                    pp["actor_" + k] = np.minimum(p, 1 - h[:, None])
            score(
                rows,
                d,
                person,
                split,
                "person",
                {k: (v - a["future"]) ** 2 for k, v in pp.items()},
                ["near", "alternate"],
                "motion",
            )
            states = {k[len(key) :]: mix[k].astype(float) for k in mix.files if k.startswith(key)}
            states.update({"actor_" + k: law[key + k].astype(float) for k in ("flip", "level", "solo", "average")})
            event = {k: events(v) for k, v in states.items()}
            event["team"] = team[key + "full"][:, :9]
            score(rows, d, panel, split, "side", {k: (v - y) ** 2 for k, v in event.items()}, NAMES[:9], "motion")

            def cost(p):
                x = p.reshape(-1, 21)
                truth = np.eye(21)[law["y"].ravel()]
                return np.c_[((x - truth) ** 2).sum(1), -(np.log(x.clip(1e-10)) * truth).sum(1)]

            score(
                rows,
                d,
                panel,
                split,
                "distribution",
                {k: cost(v) for k, v in states.items()},
                ["brier", "nll"],
                "motion",
            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasejointmetrics.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
