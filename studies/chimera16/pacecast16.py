"""Compare player choices at identical first fine-score crossings. Export local replay cues."""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from paceall16 import outcomes
from replaydesk16 import player


def main(repaired=False):
    source = "paceprior" if repaired else "paceall"
    report = "pacecastprior" if repaired else "pacecast"
    pose_cache = "poseprior" if repaired else "finepose"
    d, h, _, _ = development()
    dev = load_forecasts()[0]
    rows = []
    for split in ("teams", "maps"):
        data = np.load(OUT / f"{source}-{split}-local.npz")
        r, j = data["r"], data["j"]
        assert r.max() < len(dev)
        f = dev.iloc[r].reset_index(drop=True)
        rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy()
        p = data["fine"][:, 0]
        sort = np.lexsort((j, -p, f.seconds.to_numpy(), rd))
        eligible = sort[p[sort] >= 0.4]
        first = eligible[np.unique(rd[eligible], return_index=True)[1]]
        pose = np.load(OUT / f"{pose_cache}-local.npy", mmap_mode="r")[r, -9:, j, :2]
        speed = np.linalg.norm(np.diff(pose, axis=1), axis=2) * 8
        prior = np.linalg.norm(np.diff(h[r, -3:, j, :2], axis=1), axis=2).sum(1)
        scores = dict(fine=p, coarse=data["base"][:, 0], total8=data["total8"][:, 0], burst=speed[:, -1] - prior)
        choices = {}
        for key, score in scores.items():
            idx = np.lexsort((j, -score, r))
            unique, loc = np.unique(r[idx], return_index=True)
            choices[key] = idx[loc[np.searchsorted(unique, r[first])]]
            np.testing.assert_array_equal(r[choices[key]], r[first])
        np.testing.assert_array_equal(first, choices["fine"])
        if split == "maps":
            out = f.iloc[first][["series", "demo", "round", "seconds", "map"]].copy()
            out["audience"] = "spectator"
            out["slot"] = [player(k) for k in j[first]]
            out["text"] = [f"Watch {s} for a burst of speed in the next second." for s in out.slot]
            out.to_csv(OUT / f"{report}-local.csv", index=False)
        ok, y = outcomes(d, h, r, j)
        for key, b in choices.items():
            valid = ok[first] & ok[b]
            a = first[valid]
            other = b[valid]
            rows.append(
                dict(
                    split=split,
                    model=key,
                    calls=len(b),
                    observed=ok[b].sum(),
                    hits=y[b[ok[b]], 0].sum(),
                    paired=len(a),
                    different=(a != other).sum(),
                    fine_only=(y[a, 0] & ~y[other, 0]).sum(),
                    other_only=(~y[a, 0] & y[other, 0]).sum(),
                )
            )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    out.to_csv(OUT / f"{report}.csv", index=False)


if __name__ == "__main__":
    main()
