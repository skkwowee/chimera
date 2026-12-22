"""Bastnasite. Do the faster casualty predictions transfer to Bayberry?

Freeze every count price, including projected bomb recovery. Report
paired development differences vs untimed Learn. Strict-only controls
include twice the updates and disabling anonymous sound channels.
"""

import numpy as np
import pandas as pd
from allanitescore16 import OUT, SPLIT, bank, boot, groups, read
from bastnasitebay16 import path as bay
from bastnasiteclock16 import TEST, path
from bastnasitenet16 import path as prior


def main():
    z = bank()
    masks = groups(z)
    rows = []
    stats = {k: boot(z, i) for k, i in masks.items()}
    for s in SPLIT:
        with np.load(bay(s)) as f:
            np.testing.assert_array_equal(f["e"], z["t"]["e"])
            cost = f["cost"]
            valid = f["active"]
        base = (cost * read(z, s, "learn", prior)["count"]).sum(1)
        for model in ("integrate", "post") + (TEST if s == "strict" else ()):
            p = read(z, s, model, path)
            assert (p["count"] * ~valid).sum(1).max() < 1e-7
            estimate = (p["count"] * cost).sum(1)
            if model == "post":
                np.testing.assert_allclose(estimate, base, atol=3e-6)
            for tag, i in masks.items():
                new = (z["y"][i] - estimate[i]) ** 2
                old = (z["y"][i] - base[i]) ** 2
                rows.append(
                    dict(
                        split=s,
                        model=model,
                        scope=tag,
                        n=len(i),
                        score=new.mean(),
                        base=old.mean(),
                        **stats[tag](old - new),
                    )
                )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "bastnasitecheck.csv", index=False, float_format="%.10f")
    print(out.query("split=='strict' and scope=='all'").to_string(index=False))


if __name__ == "__main__":
    main()
