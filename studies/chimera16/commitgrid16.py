"""Five-second movement of both teams toward either site. Development only.

At cutoff, rank the two sites by current live T proximity and C4 travel
as in leanforce16. Keep all preplant timestamps. A gain of at least 300
distance units to one site and 350 more progress than to the alternative
must accompany at least 300 units of physical displacement. As in
leanreply16 a likely nav snap is excluded. Require a surviving sampled
endpoint, including after a plant. All other cases are negative, even
early round ends. There is no future survival filter. The movement label
is a direction of travel and does not imply a called strategy.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, development, load_forecasts


def focus(live, dist, travel, known):
    a = np.exp(-dist / 1200) * live[:, None]
    force = a[:, :, :5].sum(2)
    prefer = 2 * (force[:, 0] - force[:, 1]) + np.clip((travel[:, 1] - travel[:, 0]) / 1600, -2, 2) * known
    return (prefer < 0).astype(int), np.abs(np.tanh(prefer))


def endpoints(d, h, live, r, dist, nav):
    keys = ["series", "demo", "round", "seconds"]
    frame = d.iloc[r][keys].copy()
    frame.seconds += 5
    b = pd.MultiIndex.from_frame(d[keys]).get_indexer(pd.MultiIndex.from_frame(frame))
    present = b >= 0
    np.testing.assert_array_equal(h[b[present], -11], h[r[present], -1])
    absent = ~present & (round_limits(d)[r] >= 320)
    b = np.where(present, b, r)
    survives = live[b] & present[:, None]
    assert not (survives & ~live[r]).any()
    valid = (nav[r] & nav[b]).all(1)
    diff = dist[r] - dist[b]
    progress = np.where(valid[:, None], diff[..., 0], diff[..., 1])
    move = np.linalg.norm(h[r, -1, :, :3] - h[b, -1, :, :3], axis=2)
    jump = (abs(progress) > np.minimum(1600, 2 * move + 100)[:, None]).any(1)
    raw = (progress >= 300) & ((progress - progress[:, ::-1]) >= 350) & survives[:, None]
    y = raw & (move >= 300)[:, None] & ~jump[:, None]
    assert (y.sum(1) <= 1).all() and not (y & ~live[r, None]).any()
    return y, survives, absent, raw, valid, b, present


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    with np.load(OUT / "pressgrid-local.npz") as z:
        live = z["live"]
        now = z["dist"][:, :, -1]
        nav = z["nav"][:, :, -1]
    np.testing.assert_array_equal(live, h[:, -1, :, 5] > 0)
    r = np.flatnonzero(~h[:, -1, :, 13].any(1))
    with np.load(OUT / "leanclock-local.npz") as z:
        np.testing.assert_array_equal(np.flatnonzero(z["pre"]), r)
        site, confidence = focus(live[r], now[r, ..., 0].astype(float), z["travel"][r], z["known"][r])
    idx = np.arange(len(r))
    y, survives, missing, raw, valid, b, present = endpoints(d, h, live, r, now, nav)
    aim = y[idx, site]
    off = y[idx, 1 - site]
    death = np.load(OUT / "outcomes-local.npz")["when"][r]
    died = (death > 0) & (death <= 320)
    assert not (died & ~live[r]).any()
    net = died[:, 5:].sum(1) - died[:, :5].sum(1)
    rows = []
    for split, use in (("core", r < n), ("extra", r >= n)):
        for m in ["all", *sorted(d["map"].unique())]:
            ix = use if m == "all" else use & (d["map"].to_numpy()[r] == m)
            if not ix.any():
                continue
            push = aim[ix, :5].sum(1) >= 2
            help_ct = aim[ix, 5:].any(1)
            rows.append(
                dict(
                    split=split,
                    map=m,
                    n=ix.sum(),
                    live=live[r[ix]].sum(),
                    observed=present[ix].sum(),
                    missing=missing[ix].sum(),
                    survived=survives[ix].sum(),
                    fallback=(survives[ix] & ~valid[ix]).sum(),
                    raw=raw[ix].sum(),
                    movers=y[ix].sum(),
                    attack=aim[ix, :5].sum(),
                    respond=aim[ix, 5:].sum(),
                    other_attack=off[ix, :5].sum(),
                    other_response=off[ix, 5:].sum(),
                    push=push.sum(),
                    reinforce=help_ct.sum(),
                    joint=(push & help_ct).sum(),
                    opposite=(off[ix, :5].sum(1) >= 2).sum(),
                    dead_mismatch=(present[ix, None] & ((live[r[ix]] & ~died[ix]) != survives[ix])).sum(),
                    now_t=live[r[ix], :5].sum(),
                    now_ct=live[r[ix], 5:].sum(),
                )
            )
    np.savez_compressed(
        OUT / "commitgrid-local.npz",
        r=r,
        site=site,
        confidence=confidence,
        aim=aim,
        off=off,
        survives=survives,
        missing=missing,
        net=net,
        after=np.where(present, b, -1),
    )
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "commitgrid.csv", index=False)
    print(df[df["map"] == "all"].to_string(index=False))


if __name__ == "__main__":
    main()
