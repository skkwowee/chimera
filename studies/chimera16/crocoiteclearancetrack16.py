"""Where did screened teammates actually travel? Evaluate point probes
without filtering on future survival. Separately report observable follow-up."""

import numpy as np
import pandas as pd
from crocoiteclearancefuture16 import FILE as FUTURE
from crocoiteclearanceopen16 import FILE, development, read, sample
from crocoiteclearanceray16 import FILE as HULL
from crocoiteclearanceray16 import LINES, offsets
from crocoiteonairpair16 import OUT, score, units


def main():
    z = sample()
    a = read()
    d = development()[0]
    rows = []
    with np.load(FILE) as f, np.load(FUTURE) as future, np.load(HULL) as hull, np.load(LINES) as rays:
        r, p, v, s, h = [f[k] for k in ("r", "p", "v", "s", "h")]
        ids, rid = np.unique(z["r"][s], return_inverse=True)
        orig = z["x"][a["s"], np.searchsorted(z["off"], a["h"])]
        prev = z["x"][a["s"], np.searchsorted(z["off"], a["h"] - 8)]
        side, _ = offsets(orig, prev)
        unit = side[r, p, v]
        initial = orig[r, p, :3]
        past = prev[r, p, :3]
        eye = rays["out"][r, p, v, 1:5]
        body = hull["body"][r, p, v, 1:5]
        ground = hull["ground"][r, p, v, 1:5]
        for dt in (16, 32):
            valid = future["ok" + str(dt)][r, p, v]
            futureline = future["out" + str(dt)][r, p, v]
            later = z["x"][s, np.searchsorted(z["off"], h + dt), p, :3]
            lead = ((initial - past) * unit).sum(1)
            diff = later - initial
            diff[:, 2] = 0
            projected = (diff * unit).sum(1)
            for depth, j in ((48, 0), (96, 2)):
                left, right = eye[:, j : j + 2].T
                sign = np.where(left, 1, -1)
                single = left ^ right
                supported = ground[:, j : j + 2].any(1)
                unblocked = body[:, j : j + 2].any(1)
                masks = dict(
                    one=single,
                    supported=single & supported,
                    rejected=single & ~supported,
                    blocked=single & ~unblocked,
                    floor=single & unblocked & ~supported,
                    quiet=single & (abs(lead) < 5),
                    toward=single & (sign * lead >= 5),
                    away=single & (sign * lead <= -5),
                )
                actual = (np.linalg.norm(diff - unit * (sign * depth)[:, None], axis=1) <= 24) & valid
                opposite = (np.linalg.norm(diff + unit * (sign * depth)[:, None], axis=1) <= 24) & valid
                fwd = (projected * sign >= 24) & valid
                rev = (projected * sign <= -24) & valid
                opened = futureline[:, 0]
                own = futureline[:, 1]
                plan = units(dict(r=ids), rid, masks)
                score(
                    rows,
                    d,
                    plan,
                    "observed",
                    "d" + str(depth) + "t" + str(dt),
                    dict(
                        probe=np.c_[actual, fwd, opened & fwd, own & fwd].astype(float),
                        mirror=np.c_[opposite, rev, opened & rev, own & rev].astype(float),
                    ),
                    ["close", "across", "opened", "own"],
                    "mirror",
                )
                for name, mask in masks.items():
                    rows.append(
                        dict(
                            panel="raw",
                            scope=name,
                            depth=depth,
                            dt=dt,
                            n=mask.sum(),
                            observed=(valid & mask).sum(),
                            open=(opened & mask).sum(),
                            own=(own & mask).sum(),
                            close=(actual & mask).sum(),
                            mirror=(opposite & mask).sum(),
                            across=(fwd & mask).sum(),
                            opposite=(rev & mask).sum(),
                            arrived=(opened & actual & mask).sum(),
                        )
                    )
    pd.DataFrame(rows).to_csv(OUT / "crocoiteclearancetrack.csv", index=False, float_format="%.10f")


if __name__ == "__main__":
    main()
