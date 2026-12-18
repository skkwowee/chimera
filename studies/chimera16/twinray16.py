"""At least two living opponents, no incoming sampled sight at cutoff.

Count possible pre-aimed attacks under a shared target path and horizon.
Attackers can choose separate paths. Use current aim error to target torso
and freeze smoke and flash. No assumptions of simultaneous execution.
The outcome is the unique first death in the next three seconds.
"""

import numpy as np
import pandas as pd
from competition16 import degrees
from history16 import DEST, OUT, development, load_forecasts


def main():
    dev = load_forecasts()[0]
    n = len(dev)
    _, h, _, _ = development()
    state = h[:n, -1]
    live = state[..., 5] > 0
    opp = np.arange(10)[:, None] // 5 != np.arange(10) // 5
    view = np.load(OUT / "pastview-local.npz")
    seen = view["possible"][:n, -3:] & opp
    choose = live & ~seen[:, -1].any(1) & ((live[:, None, :] & opp).sum(2) >= 2)
    r, j = np.where(choose)
    a = np.arange(len(r))
    i = (1 - j[:, None] // 5) * 5 + np.arange(5)
    ix = r[:, None], i, j[:, None]
    rays = np.load(OUT / "sightpast-local.npy", mmap_mode="r")[:n, -1].any(3)
    blocked = ~rays[ix].any(1)
    clear = live[r[:, None], i] & ~view["smoke"][:n, -1][ix] & (view["flash"][:n, -1][r[:, None], i] <= 0)
    kind, clip, reload = np.load(OUT / "readystate-local.npy", mmap_mode="r")[r[:, None], -1, i].transpose(2, 0, 1)
    ready = (kind >= 4) & (clip > 0) & (reload == 0)
    theta = degrees(state)[ix]
    delta = state[r[:, None], i, :3] - state[r, j, None, :3]
    distance = np.linalg.norm(delta, axis=2)
    unit = delta[..., :2] / np.linalg.norm(delta[..., :2], axis=2, keepdims=True).clip(min=1)
    angle = np.rad2deg(np.arccos((unit @ unit.swapaxes(1, 2)).clip(-1, 1)))
    contact = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:].any(1)
    quiet = ~(contact[r, j] | contact[r, :, j]).any(1)
    unseen = ~(seen[r, :, :, j] | seen[r, :, j, :]).any((1, 2))
    out = np.load(OUT / "outcomes-local.npz")
    ticks = np.where(out["when"][:n] > 0, out["when"][:n], 999)
    when = ticks[r, j]
    killer = out["who"][r, j]
    first = (when <= 192) & ((ticks[r] <= when[:, None]).sum(1) == 1) & (killer >= 0) & (killer // 5 != j // 5)
    grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")
    clusters = np.unique(dev.series.to_numpy()[r], return_inverse=True)[1]
    draw = np.random.default_rng(1616).integers(0, 16, (5000, 16))

    def rates(mask):
        numerator = np.bincount(clusters[mask], weights=first[mask], minlength=16)[draw].sum(1)
        denominator = np.bincount(clusters[mask], minlength=16)[draw].sum(1)
        return numerator / np.where(denominator > 0, denominator, np.nan)

    results = []
    for mode, direction, limit in [("aim20", 0, 20), ("aim10", 0, 10), ("armed", 0, 20), ("reverse", 1, 20)]:
        paths = grid[r[:, None], i * 5 + j[:, None] % 5, direction, :2].any(3).reshape(len(r), 5, 8) & clear[:, :, None]
        possible = paths.sum(1).max(1)
        aim = (theta <= limit) & (ready if mode == "armed" else True)
        active = paths & aim[:, :, None]
        count = active.sum(1).max(1)
        common = (active[:, :, None, :] & active[:, None, :, :]).any(3)
        spread = np.where(common, angle, 0).max((1, 2))
        credited = first & active[a, killer % 5].any(1)
        for scope, mask in dict(
            all=r >= 0,
            wall=blocked,
            quiet=quiet & unseen,
            strict=blocked & quiet & unseen,
            multiple=possible >= 2,
            two=possible == 2,
            strict_two=(possible == 2) & quiet & blocked & unseen,
        ).items():
            ref = mask & (count == 1)
            prior = rates(ref)
            for label, flag in dict(
                none=count == 0,
                one=count == 1,
                two=count == 2,
                more=count > 2,
                multi=count >= 2,
                aligned=(count >= 2) & (spread < 30),
                cross=(count >= 2) & (spread >= 30),
            ).items():
                k = mask & flag
                if not k.any():
                    continue
                lo, hi = np.nanquantile(rates(k) - prior, [0.025, 0.975])
                results.append(
                    dict(
                        mode=mode,
                        scope=scope,
                        pressure=label,
                        targets=k.sum(),
                        windows=np.unique(r[k]).size,
                        series=dev.series.iloc[r[k]].nunique(),
                        first=first[k].sum(),
                        rate=first[k].mean(),
                        credited=credited[k].sum(),
                        vs_one=first[k].mean() - first[ref].mean(),
                        lower=lo,
                        upper=hi,
                        one_sec=(first[k] & (when[k] <= 64)).sum(),
                        hp=state[r[k], j[k], 5].mean(),
                        nearest=np.where(live[r[:, None], i], distance, np.inf)[k].min(1).mean(),
                    )
                )
    table = pd.DataFrame(results)
    table.to_csv(OUT / "twinray.csv", index=False)
    print(
        table[(table["mode"] == "aim20") & table.scope.isin(["all", "strict", "two", "strict_two"])]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
