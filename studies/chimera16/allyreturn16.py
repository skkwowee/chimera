"""Unanswered by teammates: own side quiet, opposing side unrestricted.
Count living players with a living ally at the forecast. A unique first
enemy firearm damage edge through +192 identifies one victim. Same-tick
edge ties and no damage stay negative. Round end absorbs later replies.
Shooter-conditioned geometry and short follow-up are descriptive only.
Rays project both players 0.5 seconds and ignore FOV, smoke and flashes.
"""

import numpy as np
import pandas as pd
from defuseaudit16 import round_limits
from history16 import OUT, load_forecasts


def labels(r, j):
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[..., 0]
    t = np.where(gun > 0, gun, 999)
    first = t.min((1, 2))
    unique = (first <= 192) & ((t == first[:, None, None]).sum((1, 2)) == 1)
    victim = unique[r] & (t[r, :, j].min(1) == first[r])
    shooter = t[r, :, j].argmin(1)
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    lag = t[r[:, None], mates, shooter[:, None]] - first[r, None]
    assert (lag[victim] > 0).all()
    response = victim[:, None] & (lag <= 64)
    return victim & ~response.any(1), victim, shooter, response, first[r]


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    x = np.load(OUT.parent / "chimera12/history.npy", mmap_mode="r")[:n, -1]
    live = x[:, :, 5] > 0
    quiet = ~np.load(OUT / "fireclock-local.npz")["counts"][:n, -1].reshape(n, 2, 5).any(2)
    ready = quiet & (live.reshape(n, 2, 5).sum(2) >= 2)
    assert ready.sum() == 20319
    r, j = np.where(live & np.repeat(ready, 5, axis=1))
    label, victim, shooter, response, t = labels(r, j)
    mates = j[:, None] // 5 * 5 + (j[:, None] + np.arange(1, 5)) % 5
    a = r[:, None]
    valid = live[a, mates]
    assert not (response & ~valid).any()
    dist = np.where(valid, np.linalg.norm(x[a, mates, :3] - x[r, j, None, :3], axis=2), np.inf)
    gap = dist.min(1)
    nearest = dist.argmin(1)
    distance = np.select([gap < 250, gap < 500, gap < 1000], ["lt250", "250_499", "500_999"], default="1000plus")
    projected = np.load(OUT / "projectray-local.npy", mmap_mode="r")[:n, :, :, 0, 1]
    static = np.load(OUT / "sight-local.npy", mmap_mode="r")[:n, -1, :, :, 0]
    any_enemy = (projected[a, mates].any(2) & valid).any(1)
    support = projected[a, mates, shooter[:, None]] & valid
    cover = support.any(1)
    prior = (static[a, mates, shooter[:, None]] & valid).any(1)
    mask = np.select([cover & prior, cover, prior], ["both", "projected_only", "static_only"], default="none")
    stop = round_limits(dev)[r]
    short = stop - t < 64
    assert (stop[victim] >= t[victim]).all()
    idx = np.arange(len(r))
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()[r]
    rows = []
    for scope, base, groups in [
        (
            "eligible",
            r >= 0,
            dict(all=r >= 0, distance=distance, any_enemy=any_enemy, both_quiet=quiet[r].all(1), side=j >= 5),
        ),
        (
            "first_victim",
            victim,
            dict(
                all=victim,
                projected=cover,
                static=prior,
                change=mask,
                nearest_projected=support[idx, nearest],
                short=short,
                gap_cover=np.char.add(distance, np.where(cover, "_covered", "_open")),
            ),
        ),
    ]:
        for axis, g in groups.items():
            for group in np.unique(g[base]):
                b = base & (g == group)
                v = b & victim
                full = v & ~short
                rows.append(
                    dict(
                        scope=scope,
                        axis=axis,
                        group=group,
                        players=b.sum(),
                        windows=np.unique(r[b]).size,
                        rounds=np.unique(rd[b]).size,
                        first=v.sum(),
                        unanswered=label[b].sum(),
                        rate=label[b].mean(),
                        replies=response[b].any(1).sum(),
                        reply_rate=response[v].any(1).mean() if v.any() else np.nan,
                        projected_replies=(response[b] & support[b]).any(1).sum(),
                        nearest_replies=response[idx[b], nearest[b]].sum(),
                        short=short[v].sum(),
                        short_unanswered=(label & short & v).sum(),
                        full=full.sum(),
                        full_unanswered=label[full].sum(),
                        full_reply_rate=response[full].any(1).mean() if full.any() else np.nan,
                    )
                )
    out = pd.DataFrame(rows)
    assert (out["first"] == out.unanswered + out.replies).all()
    assert (out.groupby(["scope", "axis"]).unanswered.sum() == label.sum()).all()
    out.to_csv(OUT / "allyreturn.csv", index=False)
    print(out.query("axis in ['all','distance','projected','short','change']").round(5).to_string(index=False))


if __name__ == "__main__":
    main()
