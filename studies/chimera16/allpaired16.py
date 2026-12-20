"""Paired comparisons on distinct observed responses, with series uncertainty."""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    z = dict(np.load(OUT / "allhit-local.npz"))
    r, t, j = z["r"], z["tick"], z["j"]
    prev = np.zeros(len(t), bool)
    for a in pd.Series(r).groupby(r).indices.values():
        diff = t[a, None] - t[a]
        prev[a] = ((diff > 0) & (diff <= 32)).any(1)
    rows = []
    for split in ("teams", "maps"):
        cache = dict(np.load(OUT / f"allspace-{split}-local.npz"))
        ev, k, rev, start = (cache[key] for key in ("ev", "k", "rev", "start"))
        onset = np.zeros(len(ev), bool)
        ix = np.flatnonzero(~prev[ev])
        order = ix[np.lexsort((j[ev[ix]], t[ev[ix]], r[ev[ix]]))]
        onset[order] = ~pd.DataFrame(dict(r=r[ev[order]], tick=t[ev[order]])).duplicated().to_numpy()
        out = z["reply"][ev[rev], k]
        first = np.minimum.reduceat(out, start)
        response = first < np.minimum.reduceat(z["incoming"][ev[rev], k], start)
        assert onset.sum() == 3525 and response[onset].sum() == 138
        correct = {}
        for name in ["distance", "pose", "prior", "ray", "sequence", "spaced"]:
            top = np.lexsort((k, -cache[name], rev))[start]
            correct[name] = (out[top] == first).astype(int)
        for scope, mask in dict(spaced=cache["keep"], onset=onset).items():
            a = mask & response
            for key, ctrl in [
                ("sequence", "distance"),
                ("sequence", "ray"),
                ("ray", "pose"),
                ("ray", "prior"),
                ("ray", "spaced"),
            ]:
                delta = correct[key][a] - correct[ctrl][a]
                by = pd.Series(delta).groupby(d.series.to_numpy()[r[ev[a]]]).agg(["sum", "size"])
                draw = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
                lo, hi = np.quantile(draw[:, 0] / draw[:, 1], [0.025, 0.975])
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        model=key,
                        control=ctrl,
                        eligible=mask.sum(),
                        events=a.sum(),
                        hits=correct[key][a].sum(),
                        baseline=correct[ctrl][a].sum(),
                        won=(delta > 0).sum(),
                        lost=(delta < 0).sum(),
                        gain=delta.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "allpaired.csv", index=False)
    print(out.query("split=='maps'").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
