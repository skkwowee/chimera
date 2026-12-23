"""First crossings, using earlier completed rounds only for adaptive thresholds."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import first
from crocoiteeuclasetalccal16 import OUT, PANELS, SPLITS, cache, choices, load, path, previous


def threshold(edges, r, keep, p):
    u, v = edges
    maxi = np.full(r.max() + 1, -1.0)
    np.maximum.at(maxi, r[keep], p[keep])
    # Shrink the running median toward a 25% cutoff with four pseudo-rounds.
    est = np.full(len(maxi), 0.25)
    history = maxi[v]
    for j in np.unique(u):
        obs = history[(u == j) & (history >= 0)]
        if len(obs):
            est[j] = (len(obs) * np.median(obs) + 1) / (len(obs) + 4)
    return est[r]


def calls(a, b, z, r, edges, f, split, h, m, role):
    keep = a[str(h) + "_valid"]
    y = a["y"] & ((a["lag"] - h) >= m)[:, None]
    for name in ("prior", "dosemotion", "nonemotion", "response", "soft", "fast", "wrong"):
        e, l = f[f"{split}_{h}_{m}_{name}"].transpose(1, 0, 2)
        w, hit, probs = choices(l, e, r, keep, edges, y, role, a["killer"])
        for mode, p in probs.items():
            if mode != "raw" and name != "dosemotion":
                continue
            cuts = {"fixed": 0.25}
            if mode == "raw" and name in ("prior", "dosemotion", "response"):
                cuts.update(first=0.0, adaptive=threshold(edges, r, keep, p), high=0.35)
            for scheme, cut in cuts.items():
                u = first(z, b["s"], h, w, p, keep, cut)
                assert len(np.unique(r[u])) == len(u)
                yield name + "_" + mode + "_" + scheme, u, w, hit, p


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    edges = previous(d, ids)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(cache("forecast")) as f:
        for split in SPLITS:
            for h, m in PANELS:
                n = len(np.unique(r[a[str(h) + "_valid"]]))
                lag = a["lag"] - h
                for role in ("any", "return"):
                    for name, u, w, hit, p in calls(a, b, z, r, edges, f, split, h, m, role):
                        if not len(u):
                            continue
                        late = a["y"][u, w[u]] & (lag[u] < m)
                        good = u[hit[u]]
                        miss = u[~hit[u] & ~late]
                        assert len(good) + len(miss) + late.sum() == len(u)
                        rows.append(
                            dict(
                                split=split,
                                h=h,
                                m=m,
                                role=role,
                                design=name,
                                total=n,
                                n=len(u),
                                hits=len(good),
                                late=late.sum(),
                                miss=len(miss),
                                ties=(~a["ok"][u]).sum(),
                                coverage=len(u) / n,
                                forecast=p[u].mean(),
                                precision=len(good) / len(u),
                                lead_ms=np.median(lag[good]) * 1000 / 64 if len(good) else np.nan,
                            )
                        )
                        if (
                            split == "strict"
                            and role == "any"
                            and name in ("dosemotion_raw_fixed", "dosemotion_fixed_fixed")
                        ):
                            for ix in (good, u[late], miss):
                                if len(ix):
                                    j = ix[0]
                                    print(
                                        h,
                                        m,
                                        name,
                                        ids[r[j]],
                                        z["t"][s[j]] + h,
                                        w[j],
                                        p[j],
                                        lag[j],
                                        np.flatnonzero(a["y"][j]),
                                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetalcalerts.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
