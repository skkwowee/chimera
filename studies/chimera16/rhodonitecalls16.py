"""Rhodonite. First named forecasts per development round.

Keep non-events and ties as misses. For strict spectator calls forecast
a gun HP link and its consequences. Lead is to contact. Separately
score Cobaltite's corrected CT-only calls on the original definitions,
including contact among non-escort situations as a negative if no C4
group is present. Clean requires one second before either participant's
personal gun activity for CT alarms, and before any action as defined
by Lazulite for spectator alarms.
"""

import numpy as np
import pandas as pd
from cedarview16 import first
from cobaltitebank16 import read as previous
from cobaltitecalls16 import POLICY, TASK, truth
from rhodonitefire16 import OUT, path, read, setup

TEST = (
    ("pair", 0.40),
    ("strike", 0.30),
    ("reverse", 0.08),
    ("both", 0.06),
    ("trade", 0.06),
    ("help", 0.03),
    ("late", 0.10),
)


def forecasts(o):
    with np.load(path("fire")) as f:
        np.testing.assert_array_equal(o["u"], f["u"])

        def full(key):
            a = f[key].astype(float) / 65535
            out = np.zeros((*o["possible"].shape, a.shape[1]))
            out[o["possible"]] = a
            return out

        return full("exchange"), full("step"), full("late"), full("direct")


def calls():
    z, b, u, fr, _ = setup()
    o = read()
    p, mode, late, direct = forecasts(o)
    legal = o["ok"][:, None] & (o["pair"][:, None] == np.arange(50))
    query = dict(
        pair=p.sum(2),
        strike=p[..., 1],
        reverse=p[..., 2],
        both=p[..., 0],
        trade=mode[..., 6],
        help=mode[..., 4],
        late=late.sum(2),
    )
    obs = dict(
        pair=o["ok"],
        strike=o["state"] == 1,
        reverse=o["state"] == 2,
        both=o["state"] == 0,
        trade=o["trade"],
        help=o["step"] == 4,
        late=o["first"] >= 64,
    )
    for key, cut in TEST:
        a = query[key]
        score = a.max(1)
        sel = np.flatnonzero(score >= cut)
        ix = sel[first(o["r"][sel], o["t"][sel], score[sel])]
        edge = a[ix].argmax(1)
        same = legal[ix, edge]
        ok = same & obs[key][ix]
        yield dict(
            key=key,
            cut=cut,
            rows=ix,
            edge=edge,
            p=score[ix],
            same=same,
            ok=ok,
            z=z,
            o=o,
            b=b,
            odds=p,
            mode=mode,
            direct=direct,
            late=late,
        )


def summarize(model, key, cut, score, ix, same, ok, lag, lead):
    correct = ix[ok]
    assert len(correct) and (lag[correct] <= 320).all()
    return dict(
        model=model,
        task=key,
        cut=cut,
        n=len(ix),
        coverage=len(ix) / 1777,
        hits=ok.sum(),
        miss=(~ok).sum(),
        named=same.sum(),
        pred=score.mean(),
        rate=ok.mean(),
        lead=np.median(lag[correct]) / 64,
        second=(lag[correct] >= 64).sum(),
        clean=(lead[correct] >= 64).sum(),
    )


def main():
    rows = []
    for g in calls():
        o = g["o"]
        rows.append(
            summarize("spectator", g["key"], g["cut"], g["p"], g["rows"], g["same"], g["ok"], o["first"], o["lead"])
        )
    o = previous()
    with np.load(path("eye")) as f:
        np.testing.assert_array_equal(f["u"], o["u"])
        p = f["listen"][..., :13].astype(float) / 65535
    y = truth(o)
    for j, cut in POLICY:
        score = p[..., j].max(1)
        sel = np.flatnonzero(score >= cut)
        ix = sel[first(o["r"][sel], o["t"][sel], score[sel])]
        who = p[ix, :, j].argmax(1)
        rows.append(summarize("ct", TASK[j], cut, score[ix], ix, y[ix, who, 0], y[ix, who, j], o["lag"], o["lead"]))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "rhodonitecalls.csv", index=False, float_format="%.8f")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
