"""Cobaltite. First named CT alarms per round and task, development.

Use the strict models on all 1,777 preplant rounds. The friendly call
never uses spectator eligibility or the actual carrier. Measure lead
to contact and also to the first personal action by either player.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from cobaltitefire16 import OUT, TASK, path, read, setup, truth

POLICY = ((0, 0.45), (1, 0.20), (2, 0.13), (3, 0.30), (5, 0.25), (8, 0.25), (11, 0.28))


def calls(k="fire"):
    z, b, u, fr, _ = setup()
    o = read()
    with np.load(path(k)) as f:
        np.testing.assert_array_equal(f["u"], u)
        name = "relay" if k == "fire" else "listen"
        p = f[name][..., :13].astype(float) / 65535
        price = f[name + "_value"][:, 3].astype(float) / 65535
    y = truth(o)
    for j, cut in POLICY:
        score = p[..., j].max(1)
        sel = np.flatnonzero(score >= cut)
        ids = sel[first(o["r"][sel], o["t"][sel], score[sel])]
        i = p[ids, :, j].argmax(1)
        ok = y[ids, i, j]
        yield dict(z=z, b=b, o=o, rows=ids, key=TASK[j], i=i + 5, odds=p, p=score[ids], ok=ok, cut=cut, price=price)


def main():
    rows = []
    for family in ["fire", "ear"]:
        for g in calls(family):
            o = g["o"]
            h = g["rows"]
            i = g["i"]
            ok = g["ok"]
            good = h[ok]
            lead = o["lag"][good]
            y = o["target"][h]
            hit = y[:, 0] & (o["ct"][h] == i)
            assert (lead <= 320).all() and len(lead)
            rows.append(
                dict(
                    model=family,
                    task=g["key"],
                    cut=g["cut"],
                    n=len(h),
                    coverage=len(h) / 1777,
                    hits=ok.sum(),
                    miss=(~ok).sum(),
                    pred=g["p"].mean(),
                    rate=ok.mean(),
                    lead=np.median(lead) / 64,
                    second=(lead >= 64).sum(),
                    clean=(o["lead"][good] >= 64).sum(),
                    other=(y[:, 0] & ~hit).sum(),
                    none=(~y[:, 0]).sum(),
                    contest=hit.sum(),
                    kill=(hit & y[:, 5]).sum(),
                    trade=(hit & y[:, 7]).sum(),
                    alive=(hit & y[:, 8]).sum(),
                    win=(hit & y[:, 11]).sum(),
                )
            )
    df = pd.DataFrame(rows)
    assert np.isfinite(df.select_dtypes("number")).all().all()
    df.to_csv(OUT / "cobaltitecalls.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
