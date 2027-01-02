"""After the firing tick, forecast movement only for targets still alive."""

import numpy as np
import pandas as pd
from worldrelaypeekshotcontrol16 import OUT, logistic, prepare


def main():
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
    reverse = cover & moving & (((end[r, b, :2] - now[r, b, :2]) * heading).sum(1) <= -12)
    early = (mid[r, b, 5] > 0) & moving & (((mid[r, b, :2] - now[r, b, :2]) * heading).sum(1) <= -6)
    counts = []
    for group, m in [
        ("lethal_tick", lethal),
        ("unhurt", ~lethal & ~hurt),
        ("aligned_hit", ~lethal & mine),
        ("other_hit", ~lethal & hurt & ~mine),
    ]:
        counts.append(
            dict(
                group=group,
                n=m.sum(),
                moving=moving[m].sum(),
                early_reverse=early[m].sum(),
                cover=cover[m].sum(),
                reverse=reverse[m].sum(),
                later_death=after[m].sum(),
                short=(~valid[m]).sum(),
            )
        )
    table = pd.DataFrame(counts)
    print(table.to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotinjury16_counts.csv", index=False)
    ok = ~lethal
    assert ((lag[after] > 0) & (lag[after] <= 32)).all()
    lag = lag[ok]
    state = np.c_[base, fired]
    # Remove prior HP for a matched current-health baseline.
    current = state.copy()
    np.testing.assert_allclose(current[:, 7], x[r, b, 5] / 100)
    current[:, 7] = health
    extra = np.c_[hurt, mine, hurt * norm / 25, hurt * projected, hurt * raw[:, 0]]
    designs = dict(
        pre=state[ok],
        base=current[ok],
        hit=np.c_[current, extra][ok],
        history=np.c_[current, extra, x[r, b, 5] / 100][ok],
    )
    d = d[ok].reset_index(drop=True)
    moving = moving[ok]
    fired = fired[ok]
    tasks = [("cover", cover[ok]), ("death", after[ok]), ("reverse", reverse[ok]), ("early", early[ok])]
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
        for task, y in tasks:
            for model, z in designs.items():
                p = logistic(z[:, None, :], y[:, None], masks)[:, 0]
                if task in ("reverse", "early"):
                    p[~moving] = 0
                loss = (p - y) ** 2
                if model == "pre":
                    preloss = loss
                    continue
                if model == "base":
                    ref = loss
                boot = np.bincount(s, loss - ref, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                    draws
                ].sum(1)
                top = np.argsort(-p)[:100]
                rows.append(
                    dict(
                        split=name,
                        task=task,
                        model=model,
                        prior=preloss.mean(),
                        brier=loss.mean(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        fire_prediction=p[fired].mean(),
                        top100=y[top].sum(),
                        median_ms=np.median(lag[top][y[top]]) * 1000 / 64 if task == "death" else np.nan,
                        forecast=p[top].mean(),
                        coverage=y[top].sum() / y.sum(),
                    )
                )
    table = pd.DataFrame(rows)
    print(table.round(7).to_string(index=False))
    table.to_csv(OUT / "worldrelaypeekshotinjury16_scores.csv", index=False)


if __name__ == "__main__":
    main()
