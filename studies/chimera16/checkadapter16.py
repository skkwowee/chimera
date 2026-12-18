"""Check a zero-initialized branch inside the winner pool."""

import sys

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts, windows
from reliability16 import score

# isort: split
from firstweight15 import interval
from swing15 import weights


def main():
    dev, _, _ = load_forecasts()
    _, h, _, _ = development()
    _, g = windows(dev, h)
    profile = "chain" if "--chain" in sys.argv else ("relief" if "--relief" in sys.argv else "adapter")
    if "--anticipate" in sys.argv:
        profile = "anticipate"
    if "--resolve" in sys.argv:
        profile = "resolve"
    if "--conditional" in sys.argv:
        profile = "conditional"
    if "--edge" in sys.argv:
        profile = "edge"
    if "--spatial" in sys.argv:
        profile = "spatial"
    if "--flow" in sys.argv:
        profile = "flow"
    if "--chronology" in sys.argv:
        profile = "chronology"
    if "--recent" in sys.argv:
        profile = "recent"
    if "--leader" in sys.argv:
        profile = "leader"
    if "--contest" in sys.argv:
        profile = "contest"
    if "--centered" in sys.argv:
        profile = "centered"
    if "--severity" in sys.argv:
        profile = "severity"
    if "--marginal" in sys.argv:
        profile = "marginal"
    if "--scenario" in sys.argv:
        profile = "scenario"
    if "--race" in sys.argv:
        profile = "race"
    if "--ending" in sys.argv:
        profile = "ending"
    if "--timed" in sys.argv:
        profile = "timed"
    if "--exact" in sys.argv:
        profile = "exact"
    if "--full" in sys.argv:
        profile = "full"
    if "--trade" in sys.argv:
        profile = "trade"
    if "--credit" in sys.argv:
        profile = "credit"
    if "--second" in sys.argv:
        profile = "second"
    if "--shared" in sys.argv:
        profile = "shared"
    if "--equipment" in sys.argv:
        profile = "equipment"
    if "--kitvalue" in sys.argv:
        profile = "kitvalue"
    if "--zoneactor" in sys.argv:
        profile = "zoneactor"
    if "--ring" in sys.argv:
        profile = "ring"
    if "--converge" in sys.argv:
        profile = "converge"
    if "--withdraw" in sys.argv:
        profile = "withdraw"
    if "--draft" in sys.argv:
        profile = "draft"
    if "--cueaim" in sys.argv:
        profile = "cueaim"
    if "--spotaim" in sys.argv:
        profile = "spotaim"
    if "--focus" in sys.argv:
        profile = "focus"
    if "--readywin" in sys.argv:
        profile = "readywin"
    if "--exposure" in sys.argv:
        profile = "exposure"
    samples = dict(all=dev, stable=dev[g["stable"]], changed=dev[g["changed"]])
    if profile in ("converge", "withdraw"):
        samples["postplant"] = dev[h[: len(dev), -1, 0, 13] > 0]
    modes = ["person", "peer", "event", "empty"]
    if profile == "equipment":
        modes.append("carrier")
        n = len(dev)
        present = np.load(OUT / "inventory-local.npy", mmap_mode="r")[:n, -1, :, 0].any(1)
        samples["carrying"] = dev[present & (h[:n, -1, 0, 13] == 0) & ((h[:n, -1, :5, 5] > 0).sum(1) >= 2)]
    rows = []
    for split in ["teams", "maps"]:
        parts = dict(np.load(OUT / f"rebuild-{split}-parts.npz"))
        seeds = np.load(OUT / f"{profile}-{split}-parts.npz")
        p = {"base": np.load(OUT / f"rebuild-{split}-local.npz")["mix_now"], "pool": parts["pool"]}
        pairs = []
        for key in modes:
            p[key] = seeds[key].mean(0, dtype=float)
            raw = (parts["now"] + parts["early"] + parts["tree"] + p[key]) / 4
            p["mix_" + key] = raw**0.9 / (raw**0.9 + (1 - raw) ** 0.9)
            pairs.extend([("base", "mix_" + key), ("pool", key)])
        print(split, "empty deviation", np.max(np.abs(p["empty"] - p["pool"])))
        pairs.extend([("mix_" + k, "mix_person") for k in modes[1:]])
        np.savez(OUT / f"{profile}-{split}-local.npz", **p)
        for sample, fdata in samples.items():
            ix = fdata.index.to_numpy()
            w = weights(fdata)
            y = fdata.win.to_numpy()
            for a, b in pairs:
                old = (p[a][ix] - y) ** 2
                new = (p[b][ix] - y) ** 2
                stats = score(p[b][ix], y, w)
                rows.append(
                    dict(
                        split=split,
                        sample=sample,
                        windows=len(ix),
                        control=a,
                        recipe=b,
                        reference=w @ old,
                        brier=w @ new,
                        ece=stats["ece"],
                        auc=stats["auc"],
                        **interval(fdata, w, old - new),
                    )
                )
    table = pd.DataFrame(rows)
    assert (
        len(table) == ({"equipment": 112, "converge": 88, "withdraw": 88}.get(profile, 66))
        and np.isfinite(table.select_dtypes("number")).all().all()
    )
    np.testing.assert_allclose(table.reference - table.brier, table.gain, atol=1e-9)
    table.to_csv(OUT / f"{profile}.csv", index=False)
    print(table[table["sample"] == "all"].round(7).to_string(index=False))


if __name__ == "__main__":
    main()
