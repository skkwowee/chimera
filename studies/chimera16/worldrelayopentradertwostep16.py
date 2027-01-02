"""Freeze opening pressure calls and compare immediate and delayed participant names."""

import numpy as np
import pandas as pd
from worldrelayopentraderactor16 import participants
from worldrelayopentraderclock16 import OUT, choice, collapse, data


def main():
    d, z, _, _, t, u, w = data(0, details=True)
    later, features, _, _, _, left, right = data(16, details=True)
    pos = d.index.get_indexer(later.index)
    assert (pos >= 0).all()
    np.testing.assert_array_equal(u[pos], left)
    np.testing.assert_array_equal(w[pos], right)
    n = len(d)
    row = np.arange(n)
    with np.load(OUT / "popfire-local.npz") as f:
        e = f["events"]
    label = np.zeros_like(u, bool)
    lag = np.zeros(n, int)
    for j, (key, tick) in enumerate(zip(d.kill_row, t)):
        lo, hi = np.searchsorted(e[:, 0], [key, key + 1])
        _, stamp, src, dst, gun, kind, hp = e[lo:hi].T
        ok = (
            (stamp > tick)
            & (stamp <= tick + 64)
            & (gun == 1)
            & (kind == 0)
            & (hp > 0)
            & (src >= 0)
            & (dst >= 0)
            & (src // 5 != dst // 5)
        )
        if not ok.any():
            continue
        when = stamp[ok].min()
        lag[j] = when - tick
        at = ok & (stamp == when)
        ids = np.unique(src[at] * 10 + dst[at])
        if len(ids) == 1:
            label[j] = u[j] * 10 + w[j] == ids.item()
            assert label[j].sum() == 1
    actual = participants(collapse(label)) > 0
    eligible = np.zeros(n, bool)
    eligible[pos] = True
    print(
        "opening,late,unique,timely at opening,timely at update",
        n,
        len(pos),
        label.sum(),
        label[lag >= 16].sum(),
        label[lag >= 32].sum(),
    )
    draws = np.random.default_rng(16)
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

        sample = draws.integers(s.max() + 1, size=(3000, s.max() + 1))

        forecasts = choice(z, label, masks)
        all_pressure = 1 - forecasts[:, 40]
        original = participants(collapse(forecasts)).argmax(1)
        ready = (lag == 0) | (lag > 16)
        updated = choice(features, label[pos], [(tr[pos] & ready[pos], te[pos]) for tr, te in masks])
        predicted = np.full(n, -1)
        predicted[pos] = participants(collapse(updated)).argmax(1)
        initial = actual[row, original] & (lag >= 16)
        delayed = actual[row, predicted] & (lag >= 32) & eligible
        late_pressure = 1 - choice(z, label & (lag[:, None] >= 32), masks)[:, 40]
        for policy, pressure in [("any", all_pressure), ("later", late_pressure)]:
            for budget in (50, 100, 200):
                m = np.zeros(n, bool)
                m[np.argsort(-pressure)[:budget]] = True
                diff = m * (delayed.astype(float) - initial)
                denom = np.bincount(s, m.astype(float))[sample].sum(1)
                boot = np.bincount(s, diff)[sample].sum(1) / denom.clip(min=1)
                out.append(
                    dict(
                        split=name,
                        policy=policy,
                        actual_pressure=label[m & (lag >= (32 if policy == "later" else 1))].sum(),
                        budget=budget,
                        forecast=pressure[m].sum(),
                        unique=label[m].sum(),
                        absent=(m & (lag == 0)).sum(),
                        ties=(m & (lag > 0) & ~label.any(1)).sum(),
                        before_update=(m & ~ready).sum(),
                        ineligible=(m & ready & ~eligible).sum(),
                        too_close=(m & eligible & ready & (lag > 0) & (lag < 32)).sum(),
                        initial=(m & initial).sum(),
                        frozen_at_update=(m & eligible & initial & (lag >= 32)).sum(),
                        updated=(m & delayed).sum(),
                        lo=np.quantile(boot, 0.025),
                        hi=np.quantile(boot, 0.975),
                        initial_ms=np.median(lag[m & initial]) * 1000 / 64,
                        updated_ms=np.median(lag[m & delayed] - 16) * 1000 / 64 if (m & delayed).any() else None,
                    )
                )
    table = pd.DataFrame(out)
    print(table.round(4).to_string(index=False))
    table.to_csv(OUT / "worldrelayopentradertwostep16_scores.csv", index=False)


if __name__ == "__main__":
    main()
