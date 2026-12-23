"""Marginal differences in loss averaging over all other cue combinations.
Features can be correlated even when training interventions are crossed."""

import numpy as np
import pandas as pd
from crocoiteeuclasebalancescore16 import FILE, NAMES, OUT, development, measures, pack, sample, score, units
from crocoiteeuclaseclockplayer16 import FILE as CLOCK
from crocoiteeuclaseclockplayer16 import GRID
from crocoiteeuclaseclockplayer16 import build as prior
from crocoiteeuclasecuenet16 import FILE as NET
from crocoiteeuclasecuenet16 import KIT, MODES, build, design, history
from crocoiteeuclasefirescore16 import ensemble

SPLITS = ("strict", "teams", "maps")


def bank(f, b, key):
    pp = ensemble(f, key, MODES)
    old = ensemble(b, key, ("mute", "both"))
    pp["none"], pp["sfd"] = old["mute"], old["both"]
    return pp


def audit():
    z = sample()
    with np.load(GRID) as b, np.load(KIT) as kit:
        x = design(b, kit, "combined")
        h = history(z, b)
        ok = b["live"]

        def get(k):
            return build(h, x, ok, k)

        for label, mode in (("quiet", "mute"), ("sfd", "both")):
            np.testing.assert_array_equal(get(label), prior(h, x, ok, mode))
        raw = get("quiet")
        np.testing.assert_allclose(sum((get(k) - raw for k in "sfd"), start=raw.copy()), get("sfd"))


def contrasts(costs):
    order = ["none", "s", "f", "sf", "d", "sd", "fd", "sfd"]
    v = np.stack([costs[k] for k in order])
    x = (np.arange(8)[:, None] >> np.arange(3)) & 1
    for mask in (1, 2, 4, 3, 5, 6, 7):
        include = (mask >> np.arange(3)) & 1
        tag = "".join(k for k, b in zip("sfd", include, strict=True) if b)
        positive = (2 * x - 1)[:, include > 0].prod(1) > 0
        yield tag, dict(plus=v[positive].mean(0), minus=v[~positive].mean(0))


def main():
    audit()
    rows = []
    z = sample()
    d = development()[0]
    with np.load(FILE) as a, np.load(GRID) as b, np.load(CLOCK) as c, np.load(NET) as f:
        q = a["q"]
        meta = dict(r=z["r"][a["s"]])
        plan = units(meta, q, dict(all=q >= 0))
        actors = units(meta, b["q"], dict(all=b["q"] >= 0))
        y = b["y"][:, [2, 1, 0]]
        for split in SPLITS:
            key = split + "_"
            pp = {k: v.mean(0) for k, v in bank(f, c, key).items()}
            ind = {k: (w - y) ** 2 for k, w in pp.items()}
            loss = {
                k: measures(a["actual"], pack(a, w[:, 0]), a["project"], a[key + "combat"], a["win"])
                for k, w in pp.items()
            }
            for group, costs, names in ((actors, ind, ["fraction", "dead", "kill"]), (plan, loss, NAMES)):
                score(rows, d, group, split, "raw", costs, names, "none")
                for label, v in contrasts(costs):
                    score(rows, d, group, split, label, v, names, "minus")
    pd.DataFrame(rows).to_csv(OUT / "crocoiteeuclasecuescore.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
