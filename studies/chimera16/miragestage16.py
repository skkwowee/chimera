"""Frozen development forecasts. Attribute Brier changes to realized probability shifts.
For quadratic loss, averaging over orders of adding the fixed shifts gives
delta * (2*y - first - last). No intermediate counterfactual is used for prediction.
"""

import numpy as np
import pandas as pd
from history16 import OUT, development, load_forecasts
from order16 import weights


def main():
    d = load_forecasts()[0]
    w = weights(d)
    y = d.win.to_numpy()
    t = d.seconds.to_numpy()
    pre = development()[1][: len(d), -1, 0, 13] == 0
    live = development()[1][: len(d), -1, :, 5] > 0
    awp = (np.load(OUT / "inventory-local.npy", mmap_mode="r")[: len(d), -1, :, 6] > 0) & live
    even = live[:, :5].sum(1) == live[:, 5:].sum(1)
    advantage = awp[:, :5].sum(1) - awp[:, 5:].sum(1)
    mir = d["map"].eq("mirage").to_numpy()
    audit = pd.read_csv(OUT / "finalaudit.csv")
    rows = []
    for split in ("teams", "maps"):
        m = np.load(OUT / f"territorymix-{split}-local.npz")
        patch = np.load(OUT / f"phasepatch-{split}-local.npz")
        gear = np.load(OUT / f"freezescore-{split}-local.npz")
        decay = np.load(OUT / f"prefixfit-{split}-local.npz")["decay"]
        old = np.load(OUT / f"clockweights-{split}-local.npz")["window"][1]
        freeze = np.clip(patch["combined"] + 0.5 * (gear["freeze_weapons"] - gear["both"]), 0, 1)
        end = np.clip(freeze + 0.5 * (decay - old), 0, 1)
        start = m["incumbent"]
        states = dict(
            awp=np.load(OUT / f"conversion-{split}-local.npz")["awp"],
            retake=np.load(OUT / f"conversion-{split}-local.npz")["current_awp"],
            pressure=m["pressure"],
            territory=patch["ref"],
            clock=patch["clock"],
            offset=patch["combined"],
            freeze=freeze,
            weight=end,
        )
        np.testing.assert_array_equal(states["awp"] != start, even & (advantage != 0))
        full = (y - start) ** 2 - (y - end) ** 2
        for label, group in dict(mirage=mir, other=~mir, overall=np.ones(len(d), bool)).items():
            mass = w[group].sum()
            if label != "other":
                check = audit[
                    (audit.split == split)
                    & (audit.scope == ("map" if label == "mirage" else "overall"))
                    & (audit.label == ("mirage" if label == "mirage" else "all"))
                ]
                np.testing.assert_allclose(w[group] @ full[group] / mass, check.brier_gain.item(), atol=1e-10, rtol=0)
            for phase, band in dict(
                all=np.ones(len(d), bool),
                early=pre & (t < 40),
                mid=pre & (t >= 40) & (t < 80),
                late=pre & (t >= 80),
                planted=~pre,
                ct_awp=even & (advantage < 0),
                t_awp=even & (advantage > 0),
            ).items():
                mask = group & band
                ww = w * mask / mass
                last = start
                total = np.zeros(len(d))
                for name, p in [*states.items(), ("total", end)]:
                    if name == "total":
                        np.testing.assert_allclose(total, full, atol=1e-12)
                        last = start
                    change = p - last
                    gain = (y - last) ** 2 - (y - p) ** 2
                    attribution = change * (2 * y - start - end)
                    total += attribution
                    rows.append(
                        dict(
                            split=split,
                            group=label,
                            phase=phase,
                            stage=name,
                            windows=mask.sum(),
                            mass=ww.sum(),
                            sequential=ww @ gain,
                            allocated=ww @ attribution,
                            shift=ww @ change,
                            absolute=ww @ abs(change),
                        )
                    )
                    last = p
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "miragestage.csv", index=False)
    print(
        out[((out.phase == "all") & (out.group != "overall")) | ((out.group == "mirage") & (out.stage == "total"))]
        .round(6)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
