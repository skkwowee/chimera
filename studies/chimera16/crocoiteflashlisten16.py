"""Measure incremental other-player emission information over own counts."""

import numpy as np
import pandas as pd
from crocoiteflashears16 import FILE as EXTRA
from crocoiteflashsteps16 import FILE as STEPS
from crocoiteflashten16 import FILE, NAMES, development, g, m, sample
from crocoiteflashvalue16 import clocks, score, units


def main():
    d = development()[0]
    z = sample()
    rows = []
    with np.load(FILE) as f, np.load(EXTRA) as a, np.load(STEPS) as steps:
        s, h, q, u, y = [f[k] for k in ("s", "h", "q", "u", "y")]
        np.testing.assert_array_equal(a["q"], q)
        np.testing.assert_array_equal(a["u"], u)
        b, r, masks = clocks(z, s, h)
        duel = (u == z["i"][s[q]]) | (u == z["j"][s[q]])
        ok = masks["all"][q]
        quiet = ok & a["quiet"]
        plan = units(
            b,
            r[q],
            dict(all=ok, outside=ok & ~duel, quiet=quiet, exposed=quiet & a["external"], quiet_outside=quiet & ~duel),
        )
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            bank = {k.removeprefix(split + "_"): a[k] for k in a.files if k.startswith(split + "_")}
            for field in ("q", "u"):
                np.testing.assert_array_equal(steps[field], f[field])
            bank.update({k.removeprefix(split + "_"): steps[k] for k in steps.files if k.startswith(split + "_")})
            for name in ("full", "mute"):
                bank[name] = f[split + "_" + name]
            loss = {k: (v.astype(float) - y) ** 2 for k, v in bank.items()}
            score(rows, d, plan, split, "emission", loss, NAMES, "full")
    pd.DataFrame(rows).to_csv(m.OUT / "crocoiteflashlisten.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
