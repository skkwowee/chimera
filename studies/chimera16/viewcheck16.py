"""Audit static obstruction and replay estimates. Optional local ten-slot report."""

import argparse

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from perception16 import channels


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int)
    parser.add_argument("--static", action="store_true")
    args = parser.parse_args()
    d, h, _, _ = development()
    dev, _, _ = load_forecasts()
    n = len(dev)
    rays = np.load(OUT / "sight-local.npy", mmap_mode="r")
    ref = np.load(OUT / "rayref-local.npz")
    torso = rays[ref["r"], ref["t"], ref["i"], ref["j"], 0]
    np.testing.assert_array_equal(torso, ref["visible"])
    print("Independent AWPy matches, clear", len(torso), torso.sum())
    info = channels(h, not args.static)
    live = h[:, -2:, :, 5] > 0
    valid = live[:, :, :, None] & live[:, :, None, :] & ~np.eye(10, dtype=bool)
    assert not rays[~valid].any()
    for key, z in info.items():
        if key != "flash":
            assert not z[~valid].any()
    if not args.static:
        assert not (info["unimpaired"] & ~info["clear"]).any()
        assert not (info["clear"] & ~info["available"]).any()
    side = np.arange(10) // 5
    opp = valid[:n, 1] & (side[:, None] != side)
    spotted = np.load(OUT / "spots-local.npy", mmap_mode="r")[:n, -1]
    tick = np.load(OUT / "outcomes-local.npz")["damage"][:n]
    damage = (tick > 0) & (tick <= 64)
    available = info["available"][:n, 1]
    groups = dict(
        all=opp,
        obstructed=~info["wall"][:n, 1],
        outside=info["wall"][:n, 1] & ~info["view"][:n, 1],
        available=available,
    )
    if not args.static:
        groups.update(
            smoke=available & info["smoke"][:n, 1],
            flash=info["clear"][:n, 1] & (info["flash"][:n, 1, :, None] > 0),
            unimpaired=info["unimpaired"][:n, 1],
        )
        np.testing.assert_array_equal(groups["available"], groups["smoke"] | groups["flash"] | groups["unimpaired"])
    rows = []
    for name, g in groups.items():
        mask = g & opp
        rows.append(
            dict(
                group=name,
                pairs=mask.sum(),
                windows=mask.any((1, 2)).sum(),
                spotted=spotted[mask].sum(),
                damage=damage[mask].sum(),
                spot_rate=spotted[mask].mean(),
                hit_rate=damage[mask].mean(),
            )
        )
    table = pd.DataFrame(rows)
    print(table.to_string(index=False))
    if not args.static:
        table.to_csv(OUT / "viewcheck.csv", index=False)
    if args.window is not None and not args.static:
        k = args.window
        if not 0 <= k < n:
            raise ValueError("Development index out of bounds")
        print(d.iloc[k]["map"], "development window", k)

        def slot(i):
            return ("T" if i < 5 else "CT") + str(i % 5 + 1)

        for f in (0, 1):
            print("Seconds relative to forecast", (f - 1) * 0.5)
            for i in range(10):
                if not live[k, f, i]:
                    print(slot(i), "out")
                    continue
                reasons = []
                for j in range(10):
                    if not valid[k, f, i, j]:
                        continue
                    tags = []
                    if not info["view"][k, f, i, j]:
                        tags.append("outside")
                    if not info["wall"][k, f, i, j]:
                        tags.append("blocked")
                    if info["smoke"][k, f, i, j]:
                        tags.append("smoke")
                    reasons.append(slot(j) + "=" + ("+".join(tags) if tags else "open"))
                print(slot(i), f"estimated flash left {info['flash'][k, f, i]:.2f}s", *reasons)


if __name__ == "__main__":
    main()
