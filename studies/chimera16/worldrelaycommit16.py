"""Landmark plant forecasts after an opening kill. Development only."""

import numpy as np
import pandas as pd
from worldrelayplant16 import OUT, build, choose, distances


def run():
    d, z, _, mask, code, lead = build()
    base = z[:, mask[-1].astype(bool)]
    with np.load(OUT / "exactgrid-local.npz") as f:
        idx = pd.Index(f["r"]).get_indexer(d.key)
        print("unmatched", sum(idx < 0))
        assert (idx >= 0).all()
        for field, column in [("tick", "tick"), ("killer", "k"), ("victim", "v")]:
            np.testing.assert_array_equal(f[field][idx], d[column])
        x, present, left, offsets = f["x"][idx], f["present"][idx], f["remaining"][idx], f["offsets"]
    old = x[:, np.flatnonzero(offsets == 0).item()]
    initial = distances(d, old)[0]
    home = initial[:, :5].max(1).argmax(1)
    s = np.unique(d.series, return_inverse=True)[1]
    teams = d.demo.map(lambda name: sorted(name.rsplit("-", 2)[0].split("-vs-")))
    sample = np.random.default_rng(16).integers(s.max() + 1, size=(3000, s.max() + 1))
    rows = []
    for delay in [1, 2, 5]:
        j = np.flatnonzero(offsets == 64 * delay).item()
        early = (code > 0) & (lead <= delay)
        ended = (left <= 64 * delay) & ~early
        active = ~early & ~ended
        now = x[:, j]
        live = now[:, :, 5] > 0
        assert not (now[active, :, 13] > 0).any()
        assert not (live[active] & ~present[active, j]).any()
        assert not (live[active] & (old[active, :, 5] <= 0)).any()
        ids = np.flatnonzero(active)
        n = len(ids)
        y = np.eye(3)[code[ids]]
        fresh = distances(d.iloc[ids].reset_index(drop=True), now[ids])[0]
        frozen = initial[ids] * live[ids, :, None]

        def routes(v, ids=ids):
            return np.column_stack(
                [
                    np.sort(v[np.arange(len(ids)), side, goal], axis=1)[:, -2:]
                    for side in [slice(0, 5), slice(5, 10)]
                    for goal in [home[ids], 1 - home[ids]]
                ]
            )

        status = np.c_[(now[ids, :, 5].reshape(n, 2, 5).sum(2) / 500), live[ids].reshape(n, 2, 5).sum(2) / 5]
        before, after = routes(frozen), routes(fresh)
        parts = [base[ids], status, before[:, :4], before[:, 4:], after[:, :4], after[:, 4:]]
        names = ["opening", "health", "frozen", "attack", "defense", "both"]
        flags = [
            [1, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0],
            [1, 1, 0, 1, 1, 0],
            [1, 1, 1, 0, 0, 1],
            [1, 1, 0, 0, 1, 1],
        ]
        masks = np.repeat(flags, [v.shape[1] for v in parts], axis=1)
        a = np.column_stack(parts)
        features = (a[:, None, None, :] * np.eye(3)[None, :, :, None]).reshape(n, 3, -1)

        def boot(v, ids=ids):
            return np.bincount(s[ids], weights=v, minlength=s.max() + 1)[sample].sum(1)

        denom = boot(np.ones(n))
        for split, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", teams.map("|".join).to_numpy())]:
            splits = []
            for f in np.unique(fold[ids]):
                te = fold == f
                tr = ~np.isin(s, s[te])
                if split == "team":
                    held = set(teams[te].explode())
                    tr &= teams.map(held.isdisjoint).to_numpy()
                assert not np.isin(s[tr], s[te]).any()
                splits.append((tr[ids], te[ids]))
            pred = choose(
                features, np.ones_like(y, bool), np.ones(n, bool), y, np.ones(n), splits, np.tile(masks, (1, 3))
            )
            loss = ((pred - y) ** 2).sum(2)
            for h, name in enumerate(names):
                diff = loss[h] - loss[2]
                lo, hi = np.quantile(boot(diff) / denom, [0.025, 0.975])
                p = pred[h, :, 1:]
                call = p.max(1) >= 0.5
                right = call & (p.argmax(1) + 1 == code[ids])
                remaining = lead[ids] - delay
                assert (remaining[right] > 0).all()
                rows.append(
                    dict(
                        delay=delay,
                        split=split,
                        model=name,
                        n=n,
                        early=early.sum(),
                        ended=ended.sum(),
                        plants=sum(code[ids] > 0),
                        brier=loss[h].mean(),
                        vs_frozen=diff.mean(),
                        low=lo,
                        high=hi,
                        calls=call.sum(),
                        expected=p[call].max(1).sum(),
                        hits=right.sum(),
                        far_hits=sum(right & (code[ids] == 2)),
                        five=sum(right & (remaining >= 5)),
                        false20=20 * sum(call & ~right) / len(d),
                        seconds=np.median(remaining[right]),
                    )
                )
        print(pd.DataFrame(rows[-18:-12]).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "worldrelaycommit16_scores.csv", index=False, float_format="%.8f")


if __name__ == "__main__":
    run()
