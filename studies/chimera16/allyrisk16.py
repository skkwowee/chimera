"""Offline review of first damage without a quick teammate hit on the same shooter.
Exact allied history and side silence are demo proxies. No opponent features.
A round ending within the reply interval ends the opportunity for a reply.
"""

import numpy as np
import pandas as pd
from duocall16 import fit
from gapcall16 import choose
from history16 import OUT, development, folds, load_forecasts
from social16 import peer_index


def design(h):
    x = h[:, -1]
    live = x[:, :, 5] > 0
    side = np.arange(10) // 5
    fire = np.load(OUT / "fireclock-local.npz")["counts"]
    ok = (live.reshape(-1, 2, 5).sum(2) >= 2) & ~fire[:, -1].reshape(-1, 2, 5).any(2)
    r, j = np.where(live & ok[:, side])
    allies = live[r] & (side == side[j, None]) & (j[:, None] != np.arange(10))
    delta = x[r, :, :3] - x[r, j, None, :3]
    dist = np.linalg.norm(delta, axis=2)
    nearest = np.where(allies, dist, np.inf).argmin(1)
    row = np.arange(len(r))
    gap = dist[row, nearest]
    count = allies.sum(1)
    base = np.c_[j >= 5, x[r, j, 13], count / 4]
    space = np.c_[base, np.exp(-gap / 500), gap.clip(max=2000) / 2000]
    step = (x[r, :, :2] - h[r, -2, :, :2]) / 125
    speed = np.linalg.norm(step, axis=2)
    item, clip, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r, -1, j].T
    flash = np.load(OUT / "pastview-local.npz")["flash"][r, -1, j]
    own = np.c_[
        base,
        x[r, j, 5] / 100,
        x[r, j, 6] / 100,
        speed[row, j],
        x[r, j, 11],
        fire[r, :3, j].any(1),
        h[r, -3, j, 5] > x[r, j, 5],
        flash > 0,
        item == 1,
        item == 2,
        item == 4,
        clip == 0,
        reload == 1,
    ]
    both = np.c_[own, space[:, 3:]]
    ahead = np.deg2rad(x[r, j, 3])
    facing = np.c_[np.cos(ahead), np.sin(ahead)]

    def relative(k):
        axis = delta[row, k, :2] / dist[row, k, None].clip(min=1)
        drift = step[row, k] - step[row, j]
        return np.c_[(axis * facing).sum(1), (axis * drift).sum(1), speed[row, k], (step[row, k] * step[row, j]).sum(1)]

    # Next other living ally, falling back to nearest if only one is available.
    peer = peer_index(live)
    alt = peer[r, nearest]
    alt = np.where(alt == j, peer[r, j], alt)
    assert allies[row, alt].all() and ((alt != nearest) == (count > 1)).all()
    return (
        r,
        j,
        gap,
        dict(
            space=space, own=own, both=both, relative=np.c_[both, relative(nearest)], other=np.c_[both, relative(alt)]
        ),
    )


def labels(r, j):
    g = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:, :, :, 0]
    ticks = np.where(g > 0, g, 999)
    t = ticks.min((1, 2))
    single = (ticks == t[:, None, None]).sum((1, 2)) == 1
    edge = ticks.reshape(len(g), -1).argmin(1)
    victim = (t[r] <= 192) & single[r] & (edge[r] % 10 == j)
    mates = (j[:, None] // 5) * 5 + (j[:, None] + np.arange(1, 5)) % 5
    reply = ticks[r[:, None], mates, edge[r, None] // 10].min(1)
    assert (reply[victim] > t[r][victim]).all()
    return victim & (reply > t[r] + 64), t[r], victim


def main():
    d, h, _, _ = development()
    n = len(load_forecasts()[0])
    r, j, gap, models = design(h)
    y, t, victim = labels(r, j)
    valid = r < n
    f = d.iloc[r[valid]].reset_index(drop=True)
    rd = f.groupby(["series", "demo", "round"]).ngroup().to_numpy() * 10 + j[valid]
    records = []
    print(valid.sum(), victim[valid].sum(), y[valid].sum())
    for split in ("teams", "maps"):
        pred = {k: np.full(len(r), np.nan) for k in models}
        for _, _, tr, te in folds(d, split == "maps"):
            assert not set(d.series.iloc[tr]) & set(d.series.iloc[te])
            a, b = np.isin(r, tr), np.isin(r, te)
            if not b.any():
                continue
            for key, v in models.items():
                pred[key][b] = fit(v, y, a, b)
        assert all(np.array_equal(np.isfinite(v), valid) for v in pred.values())
        p = {k: v[valid] for k, v in pred.items()}
        np.savez(OUT / f"allyrisk-{split}-local.npz", r=r[valid], j=j[valid], **p)
        for key, ctrl in [
            ("space", "space"),
            ("own", "space"),
            ("both", "own"),
            ("relative", "both"),
            ("other", "both"),
            ("relative", "other"),
            ("relative", "space"),
        ]:
            score = p[key]
            gain = (p[ctrl] - y[valid]) ** 2 - (score - y[valid]) ** 2
            by = pd.Series(gain).groupby(f.series.to_numpy()).agg(["sum", "size"])
            sums = by.to_numpy()[np.random.default_rng(16).integers(len(by), size=(5000, len(by)))].sum(1)
            lo, hi = np.quantile(sums[:, 0] / sums[:, 1], [0.025, 0.975])
            for scope, mask in dict(all=score >= 0.05, far=(score >= 0.05) & (gap[valid] >= 600)).items():
                calls = choose(rd, f.seconds.to_numpy(), mask)
                hits = calls[y[valid][calls]]
                records.append(
                    dict(
                        split=split,
                        model=key,
                        control=ctrl,
                        scope=scope,
                        brier=np.mean((score - y[valid]) ** 2),
                        gain=gain.mean(),
                        lower=lo,
                        upper=hi,
                        calls=len(calls),
                        coverage=len(calls) / len(np.unique(rd)),
                        hits=len(hits),
                        false_calls=len(calls) - len(hits),
                        forecast=score[calls].mean() if len(calls) else np.nan,
                        rate=len(hits) / len(calls) if len(calls) else np.nan,
                        lead=np.median(t[valid][hits]) / 64 if len(hits) else np.nan,
                        timely=(t[valid][hits] >= 64).sum(),
                    )
                )
    out = pd.DataFrame(records)
    out.to_csv(OUT / "allyrisk.csv", index=False)
    print(out.query("split=='maps'").round(6).to_string(index=False))


if __name__ == "__main__":
    main()
