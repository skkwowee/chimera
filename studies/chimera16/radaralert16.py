"""One prospective preplant spectator alert per round and matched historical controls.

Count any future plant within 20 seconds. Use the first threshold
crossing with a living holder outside the indicated zone. Score previous
plant models only where both had coverage. Development replays only.
"""

import numpy as np
import pandas as pd
from gapcall16 import choose
from gapdouble16 import setup
from history16 import OUT, development
from order16 import weights


def main():
    d, h, *_ = development()
    rd = d.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = d.seconds.to_numpy()
    inv = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:, -1, :, 0] > 0
    zone = np.load(OUT / "zones-local.npy", mmap_mode="r")[:, -1] > 0
    delay = np.load(OUT / "plantregion-local.npz")["delay"]
    rows = []
    for split in ("maps", "teams", "extra"):
        with np.load(OUT / f"radartree-{split}-local.npz") as z:
            r = z["r"]
            pred = {k: z[k] for k in ["plain", "blend", "logit", "logit_next", "tree_next"]}
        assert not h[r, -1, :, 13].any()
        outside = inv[r].any(1) & ~(zone[r] & inv[r]).any(1)
        t = delay[r]
        events = len(np.unique(rd[r][outside & (t <= 20)]))
        for name, p in pred.items():
            for cutoff in [0.5, 0.6, 0.75]:
                calls = choose(rd[r], sec[r], outside & (p >= cutoff))
                hit = calls[t[calls] <= 20]
                rows.append(
                    dict(
                        split=split,
                        model=name,
                        scope="alerts",
                        cutoff=cutoff,
                        n=len(calls),
                        events=events,
                        hits=len(hit),
                        miss=len(calls) - len(hit),
                        precision=len(hit) / len(calls),
                        forecast=p[calls].mean(),
                        coverage=len(hit) / events,
                        lead=np.median(t[hit]),
                        early=(t[hit] >= 5).sum(),
                    )
                )
        if split == "extra":
            continue
        ix = np.load(OUT / f"plantcall-{split}-local.npz")["ix"]
        a = np.searchsorted(r, ix)
        np.testing.assert_array_equal(r[a], ix)
        with np.load(OUT / f"plantcompete-{split}-local.npz") as z:
            refs = dict(previous=z["actual"][:, 1], binary=z["binary"][:, 0], prior_routes=z["route"][:, 1])
        g = d.iloc[ix].reset_index(drop=True)
        w = weights(g)
        y = t[a] <= 20
        assert y.sum() == 919
        diff = setup(d, ix)
        for name, p in {**refs, **{k: v[a] for k, v in pred.items()}}.items():
            loss = (p - y) ** 2
            gain = (refs["previous"] - y) ** 2 - loss
            rows.append(
                dict(
                    split=split,
                    scope="shared",
                    model=name,
                    n=len(ix),
                    brier=loss.mean(),
                    weighted=w @ loss,
                    **diff(gain),
                )
            )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "radaralert.csv", index=False)
    print(out.query("model=='blend' and (scope=='shared' or cutoff==0.6)").to_string(index=False))


if __name__ == "__main__":
    main()
