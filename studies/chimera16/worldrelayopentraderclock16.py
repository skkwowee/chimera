"""Same future damage window from three opening landmarks, without future survival selection."""

import numpy as np
import pandas as pd
from worldrelayopentradercorner16 import OUT, choice, project
from worldrelayopentraderduo16 import collapse
from worldrelayopentraderrace16 import degrees, development


def data(h, *, details=False):
    with np.load(OUT / "exactgrid-local.npz") as f:
        row, t, k, v = [f[c] for c in ("r", "tick", "killer", "victim")]
        ix = np.flatnonzero(f["offsets"] == h).item()
        x = f["x"][:, ix]
        valid = f["present"][:, ix]
        active = f["remaining"] > h
    with np.load(OUT / "riebeckite_local/crocoitefeedray-sight-local.npz") as f:
        idx = pd.MultiIndex.from_arrays([f[c] for c in "rtpw"]).get_indexer(pd.MultiIndex.from_arrays([row, t, k, v]))
        live = x[:, :, 5] > 0
        home = np.arange(10) // 5 == v[:, None] // 5
        keep = (
            (idx >= 0)
            & active
            & (valid | ~live).all(1)
            & ((home & live).sum(1) == 4)
            & ((~home & live).sum(1) == 5)
            & ~x[:, :, 13].any(1)
        )
        row, t, k, v, x, idx, live, home = [a[keep] for a in (row, t, k, v, x, idx, live, home)]
        j = np.flatnonzero(f["hs"] == h).item()
        view = f["view"][idx, j]
        veil = f["veil"][idx, j]
    n = len(row)
    d = development()[0].iloc[row].assign(kill_row=row)
    a, b = np.broadcast_arrays(np.where(live & home)[1].reshape(n, 4, 1), np.where(live & ~home)[1].reshape(n, 1, 5))
    u = np.stack([a, b], 1).reshape(n, 40)
    w = np.roll(u, 20, 1)
    r = np.arange(n)[:, None]
    line = view[r, u, w]
    smoke = veil[r, u, w]
    blocked = ~(line | smoke)
    aim = np.exp(-degrees(x)[r, u, w] / 10)
    flash = x[r, u, 14] >= 0.1
    score = aim * line * ~flash
    dist = np.linalg.norm(x[r, u, :3] - x[r, w, :3], axis=2)
    z = np.stack(
        [
            u == k[:, None],
            line,
            smoke,
            flash,
            aim,
            score,
            np.exp(-dist / 900),
            x[r, u, 5] / 100,
            x[r, u, 7] / 5000,
            (x[r, u, 8] > 0) & (x[r, u, 9] == 0),
        ],
        axis=2,
    )
    rays = project(d, x, u, w, blocked, past=h - 16)[:, :, 0]
    z = np.dstack([z, rays, rays * aim[:, :, None]])
    z = np.dstack([np.ones_like(aim), z, np.roll(z, 20, axis=1)])
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    first = np.zeros_like(line)
    lag = np.zeros(n, int)
    for j, (key, stamp) in enumerate(zip(row, t)):
        lo, hi = np.searchsorted(e[:, 0], [key, key + 1])
        _, tick, src, dst, gun, kind, hp = e[lo:hi].T
        ok = (
            (tick > stamp + 32)
            & (tick <= stamp + 64)
            & (gun == 1)
            & (kind == 0)
            & (hp > 0)
            & (src >= 0)
            & (dst >= 0)
            & (src // 5 != dst // 5)
        )
        if not ok.any():
            continue
        at = tick[ok].min()
        m = ok & (tick == at)
        ids = np.unique(src[m] * 10 + dst[m])
        if len(ids) == 1:
            first[j] = 10 * u[j] + w[j] == ids.item()
            assert first[j].sum() == 1
            lag[j] = at - stamp - h
    if details:
        return d, z, first, lag, t, u, w
    return d, z, first, lag


def run(h):
    d, z, first, lag = data(h)
    out = []
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    pair = teams.map(lambda a: "|".join(sorted(a))).to_numpy()

    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))

        p = collapse(choice(z, first, masks))
        target = collapse(first)
        top = np.argsort(-p.max(1))[:100]
        good = target[np.arange(len(d)), p.argmax(1)]
        hits = top[good[top]]
        timely = hits[lag[hits] >= 16]
        out.append(
            dict(
                tick=h,
                split=name,
                eligible=len(d),
                events=first.sum(),
                correct=len(hits),
                timely=len(timely),
                forecast=p.max(1)[top].mean(),
                wrong=first[top].sum() - len(hits),
                no_unique=100 - first[top].sum(),
                median_ms=np.median(lag[hits]) * 1000 / 64,
                coverage=len(timely) / first.sum(),
            )
        )
    return out


if __name__ == "__main__":
    table = pd.DataFrame([row for h in (0, 16, 32) for row in run(h)])
    print(table.round(5).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentraderclock16_scores.csv", index=False)
