"""Last observed same-round drops. Later pickups are labels only."""

import numpy as np
from crocoiteeuclasegaleitems16 import OUT, ROOT, DemoParser, load, tasks

FILE = OUT / "crocoiteeuclasegaledrop-local.npz"


def main():
    b, z, d, plan = load()
    s = b["s"]
    r = z["r"][s]
    t = z["t"][s]
    start = z["start"][s]
    root = ROOT.parent / "crocoiteeuclasegaledrop"
    root.mkdir(exist_ok=True)
    pos = np.zeros((len(r), 3))
    age = np.full(len(r), -1)
    pickup = np.full(len(r), -1)
    seen = np.zeros(len(r))
    future = np.zeros(len(r), bool)
    for i, (path, file, a) in enumerate(tasks()):
        cache = root / file.name
        if not cache.exists():
            parser = DemoParser(str(path))
            out = {}
            for k in ("bomb_dropped", "bomb_pickup"):
                event = parser.parse_event(k, player=["X", "Y", "Z"])
                out[k] = (
                    event.sort_values("tick")[["tick", "user_X", "user_Y", "user_Z"]].to_numpy(float)
                    if len(event)
                    else np.empty((0, 4))
                )
            temp = cache.with_suffix(".tmp.npz")
            np.savez(temp, **out)
            temp.replace(cache)
        ix = np.flatnonzero(np.isin(r, a["r"]))
        seen[ix] += 1
        with np.load(cache) as f:
            for k in ("bomb_dropped", "bomb_pickup"):
                u = f[k]
                if not len(u):
                    continue
                stamp = u[:, 0].astype(int)
                j = np.searchsorted(stamp, t[ix], "right") - 1
                good = (j >= 0) & (stamp[j] >= start[ix])
                rows = ix[good]
                when = j[good]
                if k == "bomb_dropped":
                    xyz = u[when, 1:]
                    ok = np.isfinite(xyz).all(1) & (np.linalg.norm(xyz, axis=1) > 1)
                    pos[rows[ok]] = xyz[ok]
                    age[rows[ok]] = t[rows[ok]] - stamp[when[ok]]
                else:
                    pickup[rows] = t[rows] - stamp[when]
                    lag = np.r_[stamp, 10**9][j + 1] - t[ix]
                    future[ix] = lag <= np.minimum(320, z["remaining"][s[ix]])
        print(i, flush=True)
    assert (seen == 1).all()
    np.savez(FILE, pos=pos, age=age, pickup=pickup, recovered=future)


if __name__ == "__main__":
    main()
