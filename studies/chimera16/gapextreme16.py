"""Global top 1% absolute T-minus-CT score shifts on quiet development windows.
Side indicated by a shift can differ from the score leader. First-hit timing
uses opposing firearm hits through 192 ticks, retaining ties and no damage.
Utility masks are current proxies on the indicated side's projected rays;
prior sight means any estimated cross-team opportunity over 8 prior frames.
Selection on out-of-fold scores is retrospective and cannot set live thresholds.
"""

import numpy as np
import pandas as pd
from history16 import OUT, load_forecasts
from order16 import weights


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    rd = dev.groupby(["series", "demo", "round"]).ngroup().to_numpy()
    post = np.load(OUT.parent / "chimera12/history.npy", mmap_mode="r")[:n, -1, 0, 13] > 0
    w = weights(dev)
    y = dev.win.to_numpy()
    gun = np.load(OUT / "gunlabels-local.npy", mmap_mode="r")[:n, :, :, 0]
    times = np.where((gun > 0) & (gun <= 192), gun, 193).reshape(n, 2, -1).min(2)
    t = times.min(1)
    known = times[:, 0] != times[:, 1]
    win = times.argmin(1)
    view = np.load(OUT / "pastview-local.npz")
    rival = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    possible = (view["possible"][:n] & rival).any((2, 3))
    smoke = view["smoke"][:n, -1]
    flash = view["flash"][:n, -1] > 0
    rays = np.load(OUT / "projectray-local.npy", mmap_mode="r")
    static = np.load(OUT / "sight-local.npy", mmap_mode="r")
    rows = []
    for split in ("teams", "maps"):
        ref = np.load(OUT / f"territorymix-{split}-local.npz")["incumbent"]
        z = np.load(OUT / f"gaprace-{split}-local.npz")
        r = z["r"]
        assert len(r) == 8854 and r.max() < n
        shifts = {}
        top = {}
        for model in ("forward", "reverse"):
            diff = z[model] - z["state"]
            shift = shifts[model] = diff[:, 0] - diff[:, 1]
            top[model] = np.argsort(-abs(shift), kind="stable")[: int(np.ceil(0.01 * len(r)))]
        for sign, model in enumerate(("forward", "reverse")):
            other = "reverse" if model == "forward" else "forward"
            ix = top[model]
            u = r[ix]
            shift = shifts[model][ix]
            side = (shift < 0).astype(int)
            projected = (
                rays[u, :, :, sign, :].any(3) & (np.arange(10)[None, :, None] // 5 == side[:, None, None]) & rival
            )
            new = (projected & ~static[u, -1, :, :, 0]).any((1, 2))
            cloud = (smoke[u] & projected).any((1, 2))
            blind = (flash[u, :, None] & projected).any((1, 2))
            now = possible[u, -1]
            prior = possible[u, :-1].any(1)
            correct = known[u] & (side == win[u])
            changed = np.clip(ref[u].astype(float) + 0.1 * shift, 0, 1)
            gain = (ref[u] - y[u]) ** 2 - (changed - y[u]) ** 2
            for scope, m in dict(
                all=u >= 0,
                pre=~post[u],
                post=post[u],
                smoke=cloud,
                flash=blind,
                clear_proxy=~(cloud | blind),
                prior=prior,
                no_sight=~(prior | now),
                current=now,
                new=new,
                hit=correct,
                wrong=known[u] & ~correct,
                no_hit=t[u] > 192,
            ).items():
                if not m.any():
                    continue
                a = u[m]
                good = m & correct
                rows.append(
                    dict(
                        split=split,
                        model=model,
                        scope=scope,
                        windows=len(a),
                        rounds=len(np.unique(rd[a])),
                        series=dev.series.iloc[a].nunique(),
                        mean_abs=np.abs(shift[m]).mean(),
                        favored_t=(side[m] == 0).sum(),
                        overlap=np.isin(ix[m], top[other]).sum(),
                        other_abs=np.abs(shifts[other][ix[m]]).mean(),
                        same_direction=((shifts[other][ix[m]] < 0) == side[m]).sum(),
                        indicated_first=correct[m].sum(),
                        against=(known[a] & ~correct[m]).sum(),
                        no_damage=(t[a] > 192).sum(),
                        tie=(~known[a] & (t[a] <= 192)).sum(),
                        other_correct=(known[a] & ((shifts[other][ix[m]] < 0) == win[a])).sum(),
                        median_hit_s=np.median(t[u[good]]) / 64 if good.any() else np.nan,
                        through32=(t[u[good]] <= 32).sum(),
                        through64=(t[u[good]] <= 64).sum(),
                        current_sight=now[m].sum(),
                        prior_sight=prior[m].sum(),
                        smoke=cloud[m].sum(),
                        flash=blind[m].sum(),
                        new_ray=new[m].sum(),
                        side_wins=(y[a] == (side[m] == 0)).sum(),
                        contribution=w[a] @ gain[m],
                    )
                )
    table = pd.DataFrame(rows)
    assert (table.indicated_first + table.against + table.no_damage + table.tie == table.windows).all()
    table.to_csv(OUT / "gapextreme.csv", index=False)
    print(table.query("scope=='all' or (split=='maps' and model=='forward')").round(7).to_string(index=False))


if __name__ == "__main__":
    main()
