"""Matched gapwait windows. Compare any nominal in-range step to steps
all out of range. Match by map, phase, utility, live player movement,
nearest enemy separation and elapsed time, never within the same round.
Greedy minimum-cost pairs without replacement per specification. No
causal inference: emitter location, walls and perception remain uncertain.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts


def main():
    d = load_forecasts()[0]
    r = np.load(OUT / "gaprace-teams-local.npz")["r"]
    assert len(r) == 8854 and r.max() < len(d)
    h = np.load(OUT.parent / "chimera12/history.npy", mmap_mode="r")[r, -2:]
    live = h[:, -1, :, 5] > 0
    side = np.arange(10) // 5
    pair = live[:, :, None] & live[:, None, :] & (side[:, None] != side)
    loc = h[:, -1, :, :3]
    dist = np.where(pair, np.linalg.norm(loc[:, None] - loc[:, :, None], axis=-1), np.inf).min((1, 2))
    speed = np.linalg.norm(loc[:, :, :2] - h[:, 0, :, :2], axis=-1) * live
    movers = (speed >= 50).sum(1)
    mean = speed.sum(1) / live.sum(1)
    z = np.load(OUT / "pastview-local.npz")
    field = pair & np.load(OUT / "sight-local.npy", mmap_mode="r")[r, -1].any(-1) & z["view"][r, -1]
    smoke = field & z["smoke"][r, -1]
    flash = field & (z["flash"][r, -1, :, None] > 0)
    tier = np.select(
        [(field & ~(smoke | flash)).any((1, 2)), smoke.any((1, 2)), flash.any((1, 2))], [1, 2, 3], default=0
    )
    data = np.load(OUT / "demosound-local.npz")
    assert data["available"][r].all()
    e = data["events"][r, -1, :, 1]
    emit = live & (e[..., 0] > 0)
    weight = e[..., 1, None, None] / 32
    pos = loc[:, None] * (1 - weight) + h[:, 0, None, :, :3] * weight
    gap = np.where(pair & emit[:, :, None], np.linalg.norm(pos - e[:, :, None, 3:], axis=-1), np.inf)
    inside = (gap <= e[..., 2, None]).any((1, 2))
    nearest = gap.min((1, 2))
    sources = emit.sum(1)
    team = emit[:, :5].any(1) + 2 * emit[:, 5:].any(1)
    frame = d.iloc[r].reset_index(drop=True)
    rd = frame.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    sec = frame.seconds.to_numpy()
    f = np.load(OUT / "nextfire-local.npy", mmap_mode="r")[r]
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[r, :, :, 0]
    early = ((f > 0) & (f < 64)).any(1)
    hurt = np.where(gun > 0, gun, 321).min((1, 2))
    delayed = ~early & (hurt >= 64) & (hurt <= 192)
    assert inside.sum() == 3254 and delayed[inside].sum() == 450
    edges = []
    for ids in frame.groupby(["map", tier, h[:, -1, 0, 13]]).indices.values():
        a, b = np.triu_indices(len(ids), 1)
        i, j = ids[a], ids[b]
        m = (inside[i] != inside[j]) & (sources[i] > 0) & (sources[j] > 0) & (rd[i] != rd[j])
        edges.append(np.c_[np.where(inside[i], i, j)[m], np.where(inside[i], j, i)[m]])
    i, j = np.vstack(edges).T

    def diff(v):
        return abs(v[i] - v[j])

    delta = np.c_[diff(dist), diff(sec), diff(movers), diff(mean), diff(live.sum(1)), diff(sources)]
    rows = []
    for spec, limits in dict(
        main=[200, 15, 1, 20, 2, 1],
        tight=[100, 10, 0, 15, 1, 1],
        same_side=[200, 15, 1, 20, 2, 1],
        emitter=[200, 15, 1, 20, 2, 1],
        emitter100=[200, 15, 1, 20, 2, 1],
    ).items():
        valid = (delta <= limits).all(1)
        cost = ((delta / np.maximum(limits, 1)) ** 2).sum(1)
        if spec == "same_side":
            valid &= team[i] == team[j]
        if spec.startswith("emitter"):
            limit = 100 if spec == "emitter100" else 200
            valid &= diff(nearest) <= limit
            cost += (diff(nearest) / limit) ** 2
        a = np.flatnonzero(valid)
        used = np.zeros(len(r), bool)
        chosen = []
        for k in a[np.argsort(cost[a], kind="stable")]:
            if not (used[i[k]] or used[j[k]]):
                chosen.append(k)
                used[i[k]] = used[j[k]] = True
        u, v = i[chosen], j[chosen]
        assert (rd[u] != rd[v]).all() and inside[u].all() and not inside[v].any()
        for key, idx, other in [("inside", u, v), ("outside", v, u)]:
            rows.append(
                dict(
                    spec=spec,
                    group=key,
                    pairs=len(idx),
                    rounds=np.unique(rd[idx]).size,
                    delayed=delayed[idx].sum(),
                    rate=delayed[idx].mean(),
                    only=(delayed[idx] & ~delayed[other]).sum(),
                    early=early[idx].mean(),
                    any_damage=(hurt[idx] <= 192).mean(),
                    mean_gap=dist[idx].mean(),
                    emitter_gap=nearest[idx].mean(),
                    movers=movers[idx].mean(),
                    speed=mean[idx].mean(),
                    seconds=sec[idx].mean(),
                    sources=sources[idx].mean(),
                )
            )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "gapmatch.csv", index=False)
    print(table.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
