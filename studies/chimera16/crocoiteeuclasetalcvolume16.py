"""Retrospective common-volume comparison. Threshold chosen from scores only."""

import numpy as np
import pandas as pd
from crocoiteeuclasetalcalerts16 import OUT, PANELS, SPLITS, cache, first, load, path


def main():
    b, z, d, _ = load()
    s = b["s"]
    ids, r = np.unique(z["r"][s], return_inverse=True)
    rows = []
    with np.load(path("data")) as f:
        a = dict(f)
    with np.load(cache("forecast")) as f:
        for split in SPLITS:
            for h, m in PANELS:
                k = f"{split}_{h}_{m}_"
                keep = a[str(h) + "_valid"]
                for tag in ("prior", "dosemotion", "nonemotion", "response", "wrong", "soft"):
                    _e, l = f[k + tag].transpose(1, 0, 2)
                    for role in ("any", "return"):
                        w = l.argmax(1) if role == "any" else a["killer"]
                        p = l[np.arange(len(s)), w]
                        peak = np.full(len(ids), -1.0)
                        np.maximum.at(peak, r[keep], p[keep])
                        for n in (200, 400, 700, 900):
                            cut = np.sort(peak)[-n]
                            u = first(z, s, h, w, p, keep, cut)
                            assert len(u) == n and cut > 0
                            lag = a["lag"][u] - h
                            correct = a["y"][u, w[u]]
                            hit = correct & (lag >= m)
                            rows.append(
                                dict(
                                    split=split,
                                    h=h,
                                    m=m,
                                    role=role,
                                    tag=tag,
                                    n=n,
                                    cut=cut,
                                    hits=hit.sum(),
                                    late=(correct & ~hit).sum(),
                                    miss=(~correct).sum(),
                                    forecast=p[u].mean(),
                                    precision=hit.mean(),
                                    ms=np.median(lag[hit]) * 1000 / 64 if hit.any() else np.nan,
                                )
                            )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasetalcvolume.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
