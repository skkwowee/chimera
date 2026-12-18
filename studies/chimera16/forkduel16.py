"""Does objective coverage help forecast which defender exchanges damage with the carrier?"""

import numpy as np
import pandas as pd
from forkmix16 import fit, inputs
from history16 import OUT, development, folds, load_forecasts
from order16 import interval, weights
from social16 import peer_index


def main(lane=False, flow=False):
    d, h, _, _ = development()
    ix, x = inputs(d, h)
    state = h[ix, -1]
    live = state[:, :, 5] > 0
    c = np.load(OUT / "inventory-local.npy", mmap_mode="r")[ix, -1, :5, 0].argmax(1)
    z = np.load(OUT / "forkpath-local.npz")["dist"][ix, :, -1, :, 0]
    site = z[np.arange(len(ix)), :, c].argmin(1)
    s = np.load(OUT / "forkscan-local.npz")["seen"][ix, site]
    peer = peer_index(live)[:, 5:] - 5
    r, j = np.where(live[:, 5:])
    k = j + 5
    a = c[r]
    carrier = state[r, a]
    defender = state[r, k]
    delta = carrier[:, :3] - defender[:, :3]
    dist = np.linalg.norm(delta, axis=1)

    def aim(p, sign):
        yaw, pitch = np.deg2rad(p[:, 3:5]).T
        v = np.c_[np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)]
        return (v * delta).sum(1) * sign / dist.clip(min=1)

    seen = np.load(OUT / "pastview-local.npz")["possible"][ix]
    ct = seen[r, -5:, k, a]
    t = seen[r, -5:, a, k]
    route = z[r, site[r], k]
    base = np.c_[
        x["both"][r],
        defender[:, 5:7] / 100,
        route / 1000,
        np.exp(-route / 700),
        dist / 1000,
        np.exp(-dist / 500),
        aim(defender, 1),
        aim(carrier, -1),
        ct[:, -1],
        t[:, -1],
        ct.mean(1),
        t.mean(1),
        s[r, 2].sum(1),
    ]
    fields = dict(
        base=base,
        actual=np.c_[base, s[r, 2, j]],
        peer=np.c_[base, s[r, 2, peer[r, j]]],
        frozen=np.c_[base, s[r, 3, j]],
        history=np.c_[base, s[r, :3, j]],
    )
    damage = np.load(OUT / "outcomes-local.npz")["damage"]
    targets = {"out": damage[ix[r], k, a] > 0, "in": damage[ix[r], a, k] > 0}
    if lane:
        watch = np.load(OUT / "forklane-local.npz")["watch"]
        v = watch[ix[r], site[r], a, :, j, :]
        alt = watch[ix[r], 1 - site[r], a, :, j, 1]
        swap = watch[ix[r], site[r], a, :, peer[r, j], 1]
        fields = {"base": base}
        for key, m in [
            ("actual", v[:, :, 1]),
            ("peer", swap),
            ("turn", v[:, :, 2]),
            ("aim", v[:, :, 3]),
            ("far", alt),
            ("wall", v[:, :, 0]),
        ]:
            fields[key] = np.c_[base, m.mean(1), m[:, 0]]
        targets = {
            name: (delay > 0) & (delay <= 128)
            for name, delay in [("out", damage[ix[r], k, a]), ("in", damage[ix[r], a, k])]
        }
    if flow:
        raw = np.load(OUT / "forkflow-local.npy", mmap_mode="r")
        v = raw[ix[r], k * 5 + a]
        swap = raw[ix[r], (peer[r, j] + 5) * 5 + a]
        common = np.c_[
            base,
            fields["actual"][:, -2:],
            np.linalg.norm(state[r, a, :2] - h[ix[r], -2, a, :2], axis=1) / 125,
            np.linalg.norm(state[r, k, :2] - h[ix[r], -2, k, :2], axis=1) / 125,
        ]
        fields = {"lane": common}
        for name, m in [
            ("actual", v[:, 2, :, 1]),
            ("fixed", v[:, 0, :, 1]),
            ("guard", v[:, 1, :, 1]),
            ("wall", v[:, 2, :, 0]),
            ("aim", v[:, 2, :, 2]),
            ("reverse", v[:, 3, :, 1]),
            ("peer", swap[:, 2, :, 1]),
        ]:
            fields[name] = np.c_[common, m[:, :2]]
        grid = np.load(OUT / "pathgrid-local.npy", mmap_mode="r")[ix[r], k * 5 + a, :, :2]
        fields["grid"] = np.c_[common, grid[:, 0].mean((2, 3))]
        fields["back_grid"] = np.c_[common, grid[:, 1].mean((2, 3))]
        fields["combined"] = np.c_[fields["wall"], v[:, 2, :2, 1]]
        fields["mixed"] = np.c_[fields["grid"], v[:, 2, :2, 1]]
    ids = np.flatnonzero(ix[r] < len(load_forecasts()[0]))
    f = d.iloc[ix[r[ids]]].reset_index(drop=True)
    w = weights(f)
    rows = []
    for split in ("teams", "maps"):
        for direction, y in targets.items():
            pred = {name: np.full(len(ids), np.nan) for name in fields}
            for _, _, tr, te in folds(d, split == "maps"):
                train = np.isin(ix[r], tr)
                val = np.flatnonzero(np.isin(ix[r], te))
                if len(val):
                    for name, v in fields.items():
                        pred[name][val] = fit(v, y, train, val)
            assert np.isfinite(list(pred.values())).all()
            pairs = (
                [(key, "actual") for key in fields if key != "actual"]
                if lane
                else [("base", "actual"), ("peer", "actual"), ("frozen", "actual"), ("actual", "history")]
            )
            if flow:
                pairs.extend(
                    [
                        ("lane", "wall"),
                        ("wall", "combined"),
                        ("wall", "grid"),
                        ("lane", "grid"),
                        ("grid", "mixed"),
                        ("back_grid", "grid"),
                    ]
                )
            for b, m in pairs:
                u = (pred[b] - y[ids]) ** 2
                v = (pred[m] - y[ids]) ** 2
                rows.append(
                    dict(
                        split=split,
                        target=direction,
                        control=b,
                        model=m,
                        pairs=len(ids),
                        events=y[ids].sum(),
                        reference=w @ u,
                        brier=w @ v,
                        **interval(f, w, u - v),
                    )
                )
    pd.DataFrame(rows).to_csv(
        OUT / ("forkflowhit.csv" if flow else "forkintercept.csv" if lane else "forkduel.csv"), index=False
    )


if __name__ == "__main__":
    import sys

    main("--lane" in sys.argv or "--flow" in sys.argv, "--flow" in sys.argv)
