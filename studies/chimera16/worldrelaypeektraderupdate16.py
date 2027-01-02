"""Update two-second death forecasts once the actual trade is observed."""

from pathlib import Path

import numpy as np
import pandas as pd
from gapfresh16 import rotate
from recoverfield16 import degrees, rays
from worldrelaypeekjointfocus16 import logistic
from worldrelaypeektraderlife16 import OUT, inputs, states


def data():
    d, lead, s, teams, pair, y, features, i, j, _ = inputs(resources=True)
    state, ended = states(d)
    u = np.where(state >= 3)[0]
    assert len(u) == 219 and not ended[u].any()
    trader = i[u, y[u]]
    opener = d.k.to_numpy()[u]
    np.testing.assert_array_equal(j[u, y[u]], opener)
    base = features["access"][u, :40]
    others = (j[u] == trader[:, None]) & (i[u] != opener[:, None])
    assert (others.sum(1) == 4).all()
    threats = np.where(others[:, :, None], base[:, :, [4, 5, 7, 9, 17, 19]], 0).max(1)
    initial = np.column_stack([base[np.arange(len(u)), y[u]][:, [0, 4, 5, 6, 7, 8, 11, 12, 13]], threats])
    frame = d.iloc[u].reset_index(drop=True)
    frame.attrs["map_series"] = {name: group.tolist() for name, group in pd.Series(s).groupby(d["map"].to_numpy())}
    shards = []
    for k in range(4):
        with np.load(OUT / f"camelliacue-{k}-local.npz") as f:
            shards.append((f["kills"], f["x"]))
    keys, poses = [np.concatenate(a) for a in zip(*shards, strict=True)]
    idx = pd.MultiIndex.from_arrays(keys.T).get_indexer(
        pd.MultiIndex.from_arrays([frame.key, frame.tick + lead[u], trader, opener])
    )
    assert (idx >= 0).all()
    old, x = poses[idx].transpose(1, 0, 2, 3)
    live = x[:, :, 5] > 0
    r = np.arange(len(u))
    assert live[r, trader].all() and not live[r, opener].any() and (live.sum(1) == 8).all()
    return frame, lead[u], s[u], teams.iloc[u].reset_index(drop=True), pair[u], state[u] == 4, trader, initial, old, x


def main():
    d, lead, s, teams, pair, y, trader, initial, old, x = data()
    live = x[:, :, 5] > 0
    r = np.arange(len(d))
    peer = rotate(live)[r, trader]
    wall, smoke = rays(d, x, d.age.to_numpy() + lead / 64)
    clear = wall & ~smoke & (x[:, :, 14, None] < 0.1)
    angle = np.exp(-degrees(x) / 20)
    enemy = live & (np.arange(10) // 5 != trader[:, None] // 5)
    assert (enemy.sum(1) == 4).all() and (peer != trader).all()

    def access(target):
        sight = clear[r, :, target] & enemy
        aim = angle[r, :, target] * enemy
        distance = np.linalg.norm(x[:, :, :3] - x[r, target, None, :3], axis=2)
        near = np.exp(-distance / 600) * enemy
        return np.column_stack([sight.sum(1), aim.max(1), (aim * sight).max(1), near.max(1), (near * sight).max(1)])

    now = access(trader)
    hp = np.column_stack([x[r, trader, 5:7] / 100, lead / 128])
    designs = dict(
        opening=initial,
        resources=np.c_[initial, hp],
        updated=np.c_[initial, hp, now],
        peer=np.c_[initial, hp, access(peer)],
        compact=np.c_[np.ones(len(d)), hp, now],
    )
    old_scores = pd.read_csv(Path(__file__).parent / "development/worldrelaypeektraderstack16_scores.csv")
    size = s.max() + 1
    draws = np.random.default_rng(16).integers(size, size=(3000, size))
    rows = []
    for name, fold in [("series", s % 5), ("map", d["map"].to_numpy()), ("team", pair)]:
        masks = []
        for f in np.unique(fold):
            te = fold == f
            tr = ~np.isin(s, s[te])
            if name == "map":
                tr = ~np.isin(s, d.attrs["map_series"][f])
            if name == "team":
                tr &= teams.map(set(teams[te].explode()).isdisjoint).to_numpy()
            masks.append((tr, te))
        pred = {key: logistic(z[:, None, :], y[:, None], masks)[:, 0] for key, z in designs.items()}
        err = {key: (p - y) ** 2 for key, p in pred.items()}
        expected = old_scores.query("split==@name and task=='death' and ref=='prior'").brier.iloc[0]
        np.testing.assert_allclose(err["opening"].mean(), expected, atol=1e-8)
        for key, ref in [
            ("resources", "opening"),
            ("updated", "opening"),
            ("updated", "resources"),
            ("updated", "peer"),
            ("compact", "opening"),
        ]:
            delta = err[key] - err[ref]
            boot = np.bincount(s, weights=delta, minlength=size)[draws].sum(1) / np.bincount(s, minlength=size)[
                draws
            ].sum(1)
            p = pred[key]
            ids = np.argsort(-p)[:30]
            rows.append(
                dict(
                    split=name,
                    model=key,
                    ref=ref,
                    n=len(y),
                    brier=err[key].mean(),
                    baseline=err[ref].mean(),
                    delta=delta.mean(),
                    low=np.quantile(boot, 0.025),
                    high=np.quantile(boot, 0.975),
                    logloss=np.where(y, -np.log(p), -np.log1p(-p)).mean(),
                    correct30=y[ids].sum(),
                    mean30=p[ids].mean(),
                )
            )
    print(pd.DataFrame(rows).to_string(index=False))
    pd.DataFrame(rows).to_csv(OUT / "worldrelaypeektraderupdate16_scores.csv", index=False)
    counts = pd.DataFrame(dict(lines=now[:, 0], death=y)).groupby("lines").death.agg(["size", "sum"])
    print(counts)
    counts.to_csv(OUT / "worldrelaypeektraderupdate16_counts.csv")


if __name__ == "__main__":
    main()
