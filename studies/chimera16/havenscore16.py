"""Forecast uncertainty for upcoming fights after an observed kill.

Held development scores only, one vote per clock. Binary carrier loss
means the current holder is the next unique gun casualty in 3 seconds.
For a reply, the first gun killer after cutoff has to be traded in
the following gun kill within 128 ticks and before the +192 horizon.
Delay states, paired residual and no-response states retain early
endings and ties. Series resampling conditions on the fitted forecasts.
"""

import numpy as np
import pandas as pd
from havengrid16 import FILE, SPLITS, I, J
from havennet16 import KEYS, POINTS, path
from havenvalue16 import full
from history16 import OUT, development
from tidetail16 import intervals


def targets(z, ids):
    m = len(ids)
    p = np.zeros((m, 2, 2, 50))
    for k in range(2):
        v = z["pos"][ids, k]
        hit = np.flatnonzero(v < 50)
        b = (z["delay"][ids[hit], k] >= 64).astype(int)
        p[hit, k, b, v[hit]] = 1.0
    j = p[:, 0].reshape(m, 2, 2, 25).sum(3).reshape(m, 4)
    return p[:, 0], p[:, 1], j[:, :, None] * np.eye(4)[z["reply"][ids]][:, None]


def summary(z, ids, k, hit=None, joint=None):
    carry = z["carry"][ids]
    s = k.reshape(len(ids), 2, 2, 25)
    out = dict(
        directed=full(k),
        side=full(s.sum(3)),
        pair=full(s[:, :, 0] + s[:, :, 1].reshape(-1, 2, 5, 5).transpose(0, 1, 3, 2).reshape(-1, 2, 25)),
        late=full(k[:, 1]),
        next=(k * carry[:, None, J]).sum((1, 2)),
        total=k.sum((1, 2)),
    )
    if hit is not None:
        out.update(hit=full(hit), hit_carrier=(hit * carry[:, None, J]).sum((1, 2)))
    if joint is not None:
        out.update(sequence=full(joint), reply=joint[:, :, 2].sum(1), continue_side=joint[:, :, 1].sum(1))
    return out


def main():
    d = development()[0]
    with np.load(FILE) as f:
        z = {k: f[k] for k in ("r", "tick", "pos", "delay", "reply", "carry", "held", "near", "blind")}
    rows = []
    for split in SPLITS:
        with np.load(OUT / f"fordrole-{split}-local.npz") as f:
            r = f["r"]
            ids = np.searchsorted(z["r"], r)
            np.testing.assert_array_equal(r, z["r"][ids])
            old = f["q_hazard"][:, :, I, J]
        with np.load(OUT / f"havenvalue-{split}-local.npz") as f:
            np.testing.assert_array_equal(r, f["r"])
            freq = f["freq"]
        frame = d.iloc[r]
        expected = summary(z, ids, *targets(z, ids))
        losses = {}

        def add(name, q, losses=losses, expected=expected):
            for k, p in q.items():
                v = (p - expected[k]) ** 2
                losses.setdefault(k, {})[name] = v if v.ndim == 1 else v.sum(1)

        add("linear", summary(z, ids, old))
        for key in KEYS:
            with np.load(path(split, key)) as f:
                np.testing.assert_array_equal(f["r"], r)
                np.testing.assert_array_equal(f["tick"], z["tick"][ids])
                for step in POINTS:
                    if key != "linked" and step != 200:
                        continue
                    k, h = f["q" + str(step)].astype(float).transpose(1, 0, 2, 3)
                    joint = f["joint" + str(step)].astype(float)
                    add(key if step == 200 else str(step), summary(z, ids, k, h, joint))
                    if key == "linked" and step == 200:
                        fresh = k.reshape(len(ids), 2, 2, 25).sum(3).reshape(len(ids), 4)
                        add(
                            "flat",
                            {
                                a: b
                                for a, b in summary(z, ids, k, None, fresh[:, :, None] * freq).items()
                                if a in ["sequence", "reply", "continue_side"]
                            },
                        )
        groups = dict(all=r >= 0, near=z["near"][ids], far=z["held"][ids] & ~z["near"][ids], blocked=z["blind"][ids])
        for scope, mask in groups.items():
            if scope in ("blocked", "far") and split != "strict":
                continue
            checks = []
            for task, l in losses.items():
                if task in ("hit_carrier", "next") and scope in ("all", "blocked"):
                    continue
                for ref, v in l.items():
                    if ref == "linked":
                        continue
                    checks.append((task, ref, v[mask], l["linked"][mask]))
            n = mask.sum()
            diff = np.stack([a - b for _, _, a, b in checks], axis=1)
            ci = intervals(frame.iloc[mask], np.ones(n) / n, diff)
            for j, (task, ref, a, b) in enumerate(checks):
                rows.append(
                    dict(
                        split=split,
                        scope=scope,
                        n=n,
                        task=task,
                        ref=ref,
                        base=a.mean(),
                        linked=b.mean(),
                        gain=diff[:, j].mean(),
                        low=ci["series_low"][j],
                        high=ci["series_high"][j],
                        up=ci["series_up"][j],
                    )
                )
    report = pd.DataFrame(rows)
    report.to_csv(OUT / "havenscore.csv", index=False, float_format="%.9f")
    print(
        report[
            (report.split == "strict") & (report.scope == "near") & report.ref.isin(["linear", "flat", "peer"])
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
