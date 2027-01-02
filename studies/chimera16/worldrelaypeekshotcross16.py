"""One forecast per victim and clock, adding live secondary threat geometry."""

import numpy as np
import pandas as pd
from worldrelaypeekshotcontrol16 import FILE, OUT, degrees, logistic, prepare


def cohort():
    d, fired, moving, base, cover, valid, key, t, a, b, x, now, mid, end, heading, norm, projected, raw = prepare(
        injury=True
    )
    r = np.arange(len(d))
    with np.load(OUT / "popfire-local.npz") as f:
        q, tick, src, dst, gun, kind, hp = f["events"].T
    hit = (
        (kind == 0) & (gun == 1) & (hp > 0) & (src >= 0) & (src < 10) & (dst >= 0) & (dst < 10) & (src // 5 != dst // 5)
    )

    def code(row, slot, stamp):
        return (10 * row.astype(np.int64) + slot) * 10000000 + stamp

    assert ((dst[kind == 1] >= 0) & (dst[kind == 1] < 10)).all()
    deaths = np.sort(code(q[kind == 1], dst[kind == 1], tick[kind == 1]))
    anchor = code(key, b, t)
    lethal = np.isin(anchor, deaths)
    np.testing.assert_array_equal(lethal, now[r, b, 5] <= 0)
    lag = deaths[np.searchsorted(deaths, anchor, side="right").clip(max=len(deaths) - 1)] - anchor
    after = np.searchsorted(deaths, anchor + 32, side="right") > np.searchsorted(deaths, anchor, side="right")
    np.testing.assert_array_equal(after[valid & ~lethal], end[r, b, 5][valid & ~lethal] <= 0)
    hurt = np.isin(anchor, code(q[hit], dst[hit], tick[hit]))
    mine = pd.MultiIndex.from_arrays([anchor, a]).isin(
        pd.MultiIndex.from_arrays([code(q[hit], dst[hit], tick[hit]), src[hit]])
    )
    health = now[r, b, 5] / 100
    state = np.c_[base, fired, hurt, mine, hurt * norm / 25, hurt * projected, hurt * raw[:, 0]]
    state[:, 7] = health
    order = np.lexsort((a, base[:, 1], ~fired, anchor))
    sel = order[np.r_[True, np.diff(anchor[order]) != 0]]
    sel = sel[~lethal[sel]]
    assert len(np.unique(anchor[sel])) == len(sel)
    d = d.iloc[sel].reset_index(drop=True)
    x, now, key, t, a, b, lag, y, state, anchor = [v[sel] for v in (x, now, key, t, a, b, lag, after, state, anchor)]
    r = np.arange(len(d))
    with np.load(FILE) as f:
        ids = pd.MultiIndex.from_arrays([f["r"], f["t"]])
        unique = ~ids.duplicated()
        pos = ids[unique].get_indexer(pd.MultiIndex.from_arrays([key, t]))
        assert (pos >= 0).all()
        view = f["view"][np.flatnonzero(unique)[pos], np.flatnonzero(f["off"] == -1).item()]
    other = (
        (np.arange(10) != a[:, None]) & (np.arange(10) // 5 == a[:, None] // 5) & (now[:, :, 5] > 0) & (x[:, :, 5] > 0)
    )
    clear = other & view[r, :, b] & (x[:, :, 14] < 0.1)
    theta = degrees(x)
    focus = np.exp(-theta[r, :, b] / 15)
    toward = theta[r, b, :]
    diff = x[:, :, :2] - x[r, b, None, :2]
    dist = np.linalg.norm(diff, axis=2)
    unit = diff / dist[:, :, None].clip(min=1)
    spread = (1 - (unit * unit[r, a, None]).sum(2)) / 2
    near = np.exp(-dist / 600)
    wide = (clear & (spread >= 0.25)).any(1)
    turn = (clear & (toward > 50)).any(1)
    fresh = (kind == 2) & (gun == 1) & (src >= 0) & (src < 10)
    shot = np.isin(code(key[:, None], np.arange(10)[None, :], t[:, None]), code(q[fresh], src[fresh], tick[fresh]))
    pressure = np.c_[
        clear.sum(1), (focus * clear).max(1), (near * clear).max(1), (shot & clear).any(1), now[r, a, 5] > 0
    ]
    angles = np.c_[
        (spread * clear).max(1), (spread * focus * clear).max(1), wide, turn, (clear * np.exp(-toward / 20)).max(1)
    ]
    designs = dict(base=state, pressure=np.c_[state, pressure], angles=np.c_[state, pressure, angles])
    event = key * 10 + b
    return d, designs, event, y, lag, clear, wide, turn


def main():
    d, designs, event, y, lag, clear, wide, turn = cohort()
    r = np.arange(len(d))
    counts = []
    for name, m in [
        ("all", r >= 0),
        ("single", ~clear.any(1)),
        ("extra", clear.any(1)),
        ("wide", wide),
        ("turn", turn),
    ]:
        counts.append(
            dict(
                group=name,
                clocks=m.sum(),
                positive=y[m].sum(),
                deaths=len(np.unique(event[m & y])),
                late=(m & y & (lag >= 16)).sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotcross16_counts.csv", index=False)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.str.split(r"-m[0-9]+-", regex=True).str[0].str.split("-vs-")
    assert (teams.str.len() == 2).all()
    pair = teams.map(lambda v: "|".join(sorted(v))).to_numpy()
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        losses = {}
        for model, z in designs.items():
            p = logistic(z[:, None, :], y[:, None], masks)[:, 0]
            loss = (p - y) ** 2
            losses[model] = loss
            top = np.argsort(-p)[:100]
            good = top[y[top]]
            unique = len(np.unique(event[good]))
            for ref in ["base", "pressure"] if model == "angles" else ["base"]:
                boot = np.bincount(s, loss - losses[ref], minlength=size)[draws].sum(1) / np.bincount(
                    s, minlength=size
                )[draws].sum(1)
                rows.append(
                    dict(
                        split=name,
                        model=model,
                        ref=ref,
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        forecast=p[top].mean(),
                        correct=len(good),
                        unique=unique,
                        false_or_duplicate=100 - unique,
                        coverage=unique / len(np.unique(event[y])),
                        median_ms=np.median(lag[good]) * 1000 / 64,
                        unique_250ms=len(np.unique(event[good[lag[good] >= 16]])),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(6).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotcross16_scores.csv", index=False)


if __name__ == "__main__":
    main()
