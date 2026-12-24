"""Fixed-strength transfer with alternative compact controls and replay slices."""

import numpy as np
import pandas as pd
from crocoiteeuclaserelayread16 import OUT, SPLITS, compare, panel, store


def main():
    b, z, d, q, base, keep, site, plant = panel()
    rows = []
    with (
        np.load(store("grid")) as n,
        np.load(store("control")) as ctrl,
        np.load(store("exchange")) as e,
        np.load(store("roster")) as f,
    ):
        r = n["r"]
        y = e["y"]
        counts = f["live"].reshape(-1, 2, 5).sum(2)
        for split in SPLITS:
            k = split + "_"
            base = ctrl[k + "staticPlus"]

            def adjustment(tag, k=k):
                return ((e[k + tag][:, 1:] - e[k + "access"][:, 1:]) * ctrl[k + "price"]).sum(1)

            delta = adjustment("cue")
            alt = ctrl[k + "static30"]
            direct = ctrl[k + "cuePlus"]
            full = (base + delta).clip(0, 1)
            p = dict(
                full=full,
                base=base,
                reverse=(base - delta).clip(0, 1),
                half=(base + 0.5 * delta).clip(0, 1),
                stale=(base + adjustment("stale")).clip(0, 1),
                alt=alt,
                updated=(alt + delta).clip(0, 1),
                direct=direct,
            )
            vals = {name: ((prob - y) ** 2)[:, None] for name, prob in p.items()}
            masks = dict(
                all=r >= 0,
                opening=n["age"] == 32,
                equal=counts[:, 0] == counts[:, 1],
                multiple=counts.min(1) > 1,
                clutch=counts.min(1) == 1,
            )
            for scope, mask in masks.items():
                compare(
                    rows,
                    d,
                    r,
                    mask,
                    0,
                    scope,
                    split,
                    vals,
                    [
                        ("full", "base"),
                        ("full", "direct"),
                        ("stale", "full"),
                        ("half", "full"),
                        ("reverse", "full"),
                        ("updated", "alt"),
                    ],
                    ["win"],
                )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclaserelaytest.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
