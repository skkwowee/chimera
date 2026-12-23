"""Rank surviving opponents for spectator review after a gun kill.
Restrict ranking diagnostics to observed return deaths."""

import numpy as np
import pandas as pd
from crocoiteeuclaseduelistscore16 import score, units
from crocoiteeuclaseechoexposure16 import extract
from crocoiteeuclaseechotrade16 import GRID, OUT, RAW, RAY, development, sample


def main():
    rows = []
    z = sample()
    d = development()[0]
    with np.load(GRID) as b, np.load(RAW) as a, np.load(RAY) as r, np.load(OUT / "popfire-local.npz") as e:
        q, u, _, h, _, rivals, now, _, _, trade, who, first, f = extract(z, b, a, r, e)
        eligible = first & f["alive"] & trade
        plan = units(dict(r=z["r"][b["s"]]), q, dict(all=eligible, hidden=eligible & ~now.any(1)))
        x = a["x"]
        gaze = r["gaze"]
        seen = r["seen"]
        line = r["line"]

        def ranker(step):
            loc = h - step
            pose = x[q, loc]
            distance = np.linalg.norm(pose[:, :, :3] - pose[np.arange(len(u)), u, None, :3], axis=2)
            angle = gaze[q, loc, :, u]
            access = seen[q, loc, :, u]
            view = line[q, loc, :, u]
            return dict(
                near=-distance,
                aim=-angle,
                visible=access.astype(float),
                line=view.astype(float),
                focus=access * 1000 - angle,
                combined=access * 1000 - angle - distance / 20,
            )

        values = ranker(0)
        values.update({"old_" + k: v for k, v in ranker(1).items()})
        values["uniform"] = np.zeros_like(now, dtype=float)
        costs = {}
        for name, v in values.items():
            v = np.where(rivals, v, -np.inf)
            best = (v == v.max(1, keepdims=True)) & rivals
            costs[name] = (1 - best[np.arange(len(u)), who] / best.sum(1).clip(1))[:, None]
        for ref in ("uniform", "near", "old_combined"):
            score(rows, d, plan, "observed", "rank", costs, ["error"], ref)
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaseechoreact.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
