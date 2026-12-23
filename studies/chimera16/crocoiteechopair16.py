"""Select the nearest off-line opponent independently of emissions.
Forecast a 12 degree reduction in absolute yaw gap to the opponent's
fixed decision location at +32 ticks, not just the sign of a turn.
Also forecast any shot and firearm damage to this opponent by +128.
Keep all deaths and round endings. Require quiet listener and no
current enemy line. This is a spectator analysis only.
"""

import numpy as np
import pandas as pd
from crocoiteaidscore16 import g, m, plans
from crocoitebuysite16 import rotate
from crocoiteechonet16 import development, k, poses, read, sample, wrap
from crocoitescore16 import e
from johannseniteaudit16 import slot


def prepare(d, z):
    off, x = poses(z)
    pre, mid, now = z["x"].transpose(1, 0, 2, 3)
    last = x[:, np.searchsorted(off, 64)]
    ids = np.arange(10)
    live = z["live"]
    at = (100 * z["r"][:, None].astype(np.int64) + ids) * 10**7 + z["t"][:, None]
    log = k.events()

    def count(name, when, lo, hi):
        val = log[name]
        return np.searchsorted(val, when + hi, "right") - np.searchsorted(val, when + lo, "right")

    quiet = live & ~z["clear"][:, 2].any(2) & (count("shot", at, -32, 0) == 0) & (count("take", at, -32, 0) == 0)
    delta = now[:, None, :, :3] - now[:, :, None, :3]
    dist = np.linalg.norm(delta, axis=3)
    ok = live[:, None, :] & (ids[:, None] // 5 != ids // 5)
    near = np.where(ok, dist, np.inf).argmin(2)
    r, i = np.where(quiet)
    j = near[r, i]

    def bearing(x):
        return np.rad2deg(np.arctan2(x[:, 1], x[:, 0]))

    angle = bearing(delta[r, i, j])
    gap = wrap(angle - now[r, i, 3])
    use = (dist[r, i, j] <= 2000) & (abs(gap) >= 20) & (abs(gap) <= 150) & ~z["clear"][r, 1, i, j]
    r, i, j, angle, gap = (a[use] for a in (r, i, j, angle, gap))
    side = np.sign(gap)

    def motion(a, b, u):
        return np.linalg.norm(a[r, u, :3] - b[r, u, :3], axis=1)

    def progress(a, b):
        return (wrap(b[r, i, 3] - a[r, i, 3]) * side).clip(-45, 45)

    gapafter = abs(wrap(angle - last[r, i, 3]))
    turn = (last[r, i, 5] > 0) & (gapafter <= abs(gap) - 12)
    key = (z["r"][r].astype(np.int64) * 100 + 10 * i + j) * 10**7 + z["t"][r]
    hit = count("pair", key, 0, 128) > 0
    shot = count("shot", at[r, i], 0, 32) > 0
    reach = dist[r, i, j]
    first = progress(pre, mid)
    second = progress(mid, now)
    roles = np.c_[i < 5, i == z["i"][r], j == z["i"][r], j == z["j"][r]]
    base = np.c_[
        roles,
        abs(gap),
        side,
        reach,
        np.exp(-reach / 600),
        delta[r, i, j, 2],
        now[r, i, 5:12],
        now[r, j, 5:12],
        motion(pre, now, i),
        motion(pre, now, j),
        motion(mid, now, i),
        motion(mid, now, j),
        z["angle"][r, 2, j, i],
        z["clear"][r, 2, j, i],
        now[r, i, 14] > 0,
        now[r, j, 14] > 0,
        (z["t"][r] - z["start"][r]) / 64,
        live[r, :5].sum(1),
        live[r, 5:].sum(1),
    ]
    geo = np.c_[base, first, second, abs(second), abs(first), first * second]
    f = read(z)
    prior = np.zeros((len(now), 10, 4))
    prior[f["row"], f["u"], f["h"]] = np.exp(-f["lag"] / 16)
    peer = rotate(live)[r, j]

    def cues(u, h):
        v = prior[r, u, h : h + 2]
        return np.c_[v, v > 0, v * np.exp(-reach[:, None] / 900)]

    c = cues(j, 0)
    designs = dict(
        base=base,
        geo=geo,
        full=np.c_[geo, c],
        wrong=np.c_[geo, cues(peer, 0)],
        older=np.c_[geo, cues(j, 2)],
        step=np.c_[geo, c[:, 1::2]],
        gun=np.c_[geo, c[:, ::2]],
    )
    print("sample", len(r), len(np.unique(z["r"][r])), turn.mean(), shot.mean(), hit.mean())
    return r, i, j, np.c_[turn, shot, hit].astype(float), designs, prior[r, j]


def main():
    d = development()[0]
    z = sample()
    r, i, j, y, designs, v = prepare(d, z)
    tok = dict(r=z["r"][r], t=z["t"][r])
    masks = dict(all=r >= 0, shot=v[:, 0] > 0, step=(v[:, 1] > 0) & (v[:, 0] == 0), silent=(v[:, :2] == 0).all(1))
    rows = []
    for split, cv in g.clocks(d, dict(r=np.array([], int)), tok["r"]):
        p = {}
        for name, features in designs.items():
            if split != "strict" and name not in ("geo", "full"):
                continue
            pred = np.zeros_like(y)
            for tr, te in zip(*cv, strict=True):
                a, st = m.transform(features, tr)
                coef = np.stack([m.logistic(a, b[tr], penalty=160) for b in y.T], 1)
                pred[te] = m.expit(st(features[te]) @ coef)
            p[name] = pred
        for scope, mask in masks.items():
            ids, reduce = plans(tok, mask)["round"]
            meta = d.iloc[ids].reset_index(drop=True)
            err = {k: reduce((a - y) ** 2) for k, a in p.items()}
            for name, a in err.items():
                if name != "full":
                    g.summarize(
                        rows, meta, "nearest", split, scope, name + "_vs_full", ["turn", "fire", "hit"], a, err["full"]
                    )
            print(split, scope, len(ids), {k: v.mean(0).round(6).tolist() for k, v in err.items()})
            for cut in (0.3, 0.4, 0.5):
                sel = e.first_crossing(tok, np.where(mask, p["full"][:, 0], -1), cut)
                if not len(sel):
                    continue
                hit = y[sel, 0]
                rows.append(
                    dict(
                        panel="alert",
                        split=split,
                        scope=scope,
                        design="full",
                        endpoint="turn",
                        cut=cut,
                        n=len(sel),
                        eligible=len(ids),
                        hits=hit.sum(),
                        forecast=p["full"][sel, 0].mean(),
                        observed=hit.mean(),
                    )
                )
                if split == "strict" and scope == "shot" and cut == 0.4:
                    for keep in (hit > 0, hit == 0):
                        q = sel[keep]
                        if not len(q):
                            continue
                        u = q[p["full"][q, 0].argmax()]
                        rr = d.iloc[tok["r"][u]]
                        print(rr.demo, rr["round"], tok["t"][u], slot(i[u]), slot(j[u]), p["full"][u], y[u])
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteechopair.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
