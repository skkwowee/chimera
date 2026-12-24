"""First defuse attempts and pre-attempt approaches on all development postplants."""

import numpy as np
from crocoiteeuclasenorthnet16 import panel
from crocoiteeuclasespurdata16 import resources
from crocoiteeuclaseweftdata16 import OUT, store
from fuseclock16 import rounds


def main():
    b, z, d, q, base, keep, site, plant = panel()
    code = d.groupby(["series", "demo"]).ngroup().to_numpy()
    key = code[z["r"][b["s"]]]
    lookup = {k: i for i, k in enumerate(key)}
    ix = np.array([lookup[k] for k in key])
    for name in ["strict", "teams", "maps"]:
        for tag in ["_tr", "_te"]:
            v = b[name + tag]
            np.testing.assert_array_equal(v[:, ix], v)
    with np.load(OUT / "fusekit-local.npz") as kit:
        starts = dict(zip(kit["r"], kit["tick"] - np.rint(kit["clock"] * 64).astype(int), strict=True))
    rows = []
    attempts = 0
    for r, start, bomb, x, c in rounds(d):
        doing = (x[:, 5:, 1] > 0) & (x[:, 5:, 0] > 0)
        ticks = np.where(doing.any(1))[0]
        tap = ticks[0] if len(ticks) else len(x)
        attempts += int(len(ticks) > 0)
        live = x[:, :, 0] > 0
        dist = np.linalg.norm(x[:, 5:, 2:5] - bomb, axis=2)
        near = (dist <= 100) & live[:, 5:]
        # First eligible close approach for each CT, independent of later defuse activity.
        samples = []
        for j in range(5):
            eligible = np.flatnonzero(near[32:tap, j])
            if len(eligible):
                samples.append((32 + eligible[0], j + 5, False))
        if tap < len(x) and tap >= 32:
            samples.append((tap, doing[tap].argmax() + 5, True))
        for t, j, actual in samples:
            if not live[t, :5].any():
                continue
            when = t + np.arange(-32, 129)
            valid = when < len(x)
            pos = when.clip(max=len(x) - 1)
            active = doing[pos, j - 5] & valid
            rows.append(
                dict(
                    r=r,
                    tick=start + t,
                    age=t,
                    elapsed=start + t - starts[r],
                    src=lookup[code[r]],
                    j=j,
                    actual=actual,
                    bomb=bomb,
                    x=x[pos],
                    cue=c[pos][:, :, [4, 6, 5]],
                    valid=valid,
                    active=active,
                )
            )
    o = {k: np.array([a[k] for a in rows]) for k in rows[0]}
    live = o["x"][:, 32, :, 0] > 0
    kit, equipment = resources(d, o, live)
    actual = o["actual"]
    print("attempts", attempts, "actual", actual.sum(), "all", len(live), "rounds", len(np.unique(o["r"])))
    print("multi", sum(actual & (live[:, 5:].sum(1) > 1)), "held", sum(actual & o["active"][:, 32:65].all(1)))
    np.savez(store("tap"), **o, kit=kit, equipment=equipment)


if __name__ == "__main__":
    main()
