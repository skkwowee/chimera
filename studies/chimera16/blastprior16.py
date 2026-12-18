"""Check pre-cut combat activity in blast strata. Some activity follows the blast."""

from pathlib import Path

import numpy as np
import pandas as pd
from history16 import DEST, OUT, development, load_forecasts
from perception16 import channels


def main():
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    np.testing.assert_array_equal(d.win[:n], dev.win)
    info = channels(h, True)
    with np.load(OUT / "blastgeom-local.npz") as data:
        count, age, delay, distance = [data[k][:n] for k in ("count", "age", "delay", "distance")]
    np.testing.assert_array_equal(count > 0, info["smoke"][:n, -1])
    side = np.arange(10) // 5
    active = (count == 1) & (side[:, None] != side)
    available = active & info["available"][:n, -1] & (info["flash"][:n, -1, :, None] <= 0)
    hit = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    fire = np.load(OUT / "fireclock-local.npz")["counts"][:n]
    prior = np.load(DEST / "contact_local.npy", mmap_mode="r")[:n, -4:]
    rows = []
    for scope, mask in (("all", active), ("available", available), ("middle", available & (age >= 64) & (age < 1152))):
        for label, subset in (
            ("none", delay == 999),
            ("off", (distance > 100) & (delay <= 128)),
            ("near", (distance <= 100) & (delay <= 128)),
        ):
            r, a, b = np.where(mask & subset)
            y = (hit[r, a, b] > 0) & (hit[r, a, b] <= 64)
            for bins in (1, 4):
                pair = prior[r, -bins:, a, b].any(1) | prior[r, -bins:, b, a].any(1)
                actor = fire[r, -bins:, a].any(1)
                target = fire[r, -bins:, b].any(1)
                quiet = ~(pair | actor | target)
                for group, m in (
                    ("all", r >= 0),
                    ("no_pair", ~pair),
                    ("no_actor_fire", ~actor),
                    ("quiet", quiet),
                    ("active", ~quiet),
                ):
                    rows.append(
                        dict(
                            scope=scope,
                            blast=label,
                            history_seconds=bins / 2,
                            subset=group,
                            pairs=m.sum(),
                            windows=np.unique(r[m]).size,
                            series=dev.series.iloc[r[m]].nunique(),
                            pair_hit=pair[m].sum(),
                            actor_fired=actor[m].sum(),
                            target_fired=target[m].sum(),
                            damage=y[m].sum(),
                            rate=y[m].mean() if m.any() else np.nan,
                        )
                    )
    t = pd.DataFrame(rows)
    base = pd.read_csv(Path(__file__).parent / "development" / "blastray.csv").set_index(["scope", "blast"])
    for item in t[t.subset == "all"].itertuples():
        ref = base.loc[(item.scope, item.blast)]
        assert ref.pairs == item.pairs and ref.damage == item.damage
    print(t[(t.scope == "middle")].round(4).to_string(index=False))
    t.to_csv(Path(__file__).parent / "development" / "blastprior.csv", index=False)


if __name__ == "__main__":
    main()
