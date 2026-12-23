"""Time-order reply diagnostics. Only count new damage after the
checkpoint. No opening-conditioned group is used as a forecast input."""

import numpy as np
import pandas as pd
from crocoiteclearancecheck16 import OUT, first
from crocoiteclearancelead16 import FILE, development, g, sample
from crocoiteonairpair16 import events


def main():
    z = sample()
    d = development()[0]
    count = events(z)
    rows = []
    with np.load(FILE) as f:
        s, h, p, v, y, ok = [f[k] for k in ("s", "h", "p", "v", "y", "ok")]
        stop = h + 32
        end = np.maximum(stop, np.minimum(128, np.minimum(z["remaining"][s], z["plant"][s] - z["t"][s] - 1)))
        base = z["r"][s].astype(np.int64) * 100
        key = (base + 10 * p + v) * 10**7 + z["t"][s]
        actor = (base + p) * 10**7 + z["t"][s]
        prior = count("pair", h, stop, key) > 0
        later = count("pair", stop, end, key) > 0
        death = count("dead", stop, end, actor) > 0
        win = d.win.to_numpy()[z["r"][s]] == (p < 5)
        for split, _ in g.clocks(d, dict(r=np.array([], int)), z["r"]):
            prob = f[split + "_forward"][:, 1]
            j = first(z, s, h, p, prob, h >= 0, 0.30)
            for mode, sel in dict(all=ok, clean=ok & ~prior).items():
                for name, mask in dict(
                    open=y[:, 1] > 0,
                    closed=y[:, 1] == 0,
                    persistent=(y[:, 1] > 0) & (y[:, 0] > 0),
                    own=(y[:, 1] > 0) & (y[:, 3] > 0) & (y[:, 4] == 0),
                ).items():
                    b = j[sel[j] & mask[j]]
                    rows.append(
                        dict(
                            split=split,
                            scope=mode,
                            design=name,
                            n=len(b),
                            before=prior[b].sum(),
                            after=later[b].sum(),
                            dead=death[b].sum(),
                            won=win[b].sum(),
                            forecast=prob[b].mean(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteclearanceafter.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
