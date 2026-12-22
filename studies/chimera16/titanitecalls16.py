"""Titanite. First named recovery calls per development round.

All forecasts are available at the pause. Score selected calls,
including earlier endings, by all outcomes and by whether a full second
remained. Compare team-only, conditional logit and spectator forecasts.
"""

import numpy as np
import pandas as pd
from titanitefire16 import OUT, TASK, first, path, read, setup

CUT = (0.5, 0.35, 0.45, 0.3, 0.18, 0.25)


def predictions(o, k):
    with np.load(path(k)) as f:
        np.testing.assert_array_equal(o["u"], f["u"])
        if k == "base":
            return f["strict"][..., None]
        return f["strict_" + ("listen" if k == "ear" else "race")].astype(float) / 65535


def calls(k="fire"):
    z, b, u, fr, _ = setup()
    o = read()
    p = predictions(o, k)
    for j, cut in enumerate(CUT[: p.shape[-1]]):
        score = p[..., j].max(1)
        sel = np.flatnonzero(score >= cut)
        ids = sel[first(o["r"][sel], o["t"][sel], score[sel])]
        i = p[ids, :, j].argmax(1)
        ok = o["y"][ids, i, j]
        yield dict(z=z, b=b, o=o, rows=ids, key=TASK[j], i=i, odds=p, p=score[ids], ok=ok, cut=cut)


def main():
    rows = []
    for family in ["fire", "base", "ear"]:
        for g in calls(family):
            o = g["o"]
            h = g["rows"]
            i = g["i"]
            ok = g["ok"]
            lead = o["wait"][h][ok]
            pick = o["y"][h, i, 0]
            assert (lead <= 320).all() and (lead > 0).all()
            y = o["y"][h]
            rows.append(
                dict(
                    model=family,
                    task=g["key"],
                    cut=g["cut"],
                    n=len(h),
                    coverage=len(h) / 903,
                    hits=ok.sum(),
                    miss=(~ok).sum(),
                    pred=g["p"].mean(),
                    rate=ok.mean(),
                    lead=np.median(lead) / 64,
                    second=(lead >= 64).sum(),
                    other=(y[..., 0].any(1) & ~pick).sum(),
                    none=(~y[..., 0].any(1)).sum(),
                    picked=pick.sum(),
                    alive=y[np.arange(len(h)), i, 2].sum(),
                    plant=y[np.arange(len(h)), i, 3].sum(),
                    win=y[np.arange(len(h)), i, 5].sum(),
                )
            )
    df = pd.DataFrame(rows)
    assert np.isfinite(df.select_dtypes("number")).all().all()
    df.to_csv(OUT / "titanitecalls.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
