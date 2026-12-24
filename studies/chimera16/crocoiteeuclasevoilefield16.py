"""Read both players at the kill. Distinguish orientation, exposure and first damage."""

import numpy as np
from crocoiteeuclasebatisteturn16 import death_time
from crocoiteeuclaseheddlefield16 import axis, project, unit
from crocoiteeuclaselumenfield16 import rotate
from crocoiteeuclasespoolfield16 import hits
from crocoiteeuclasevoilefuture16 import read, spool, store


def main():
    o, f, ray = [read(k, spool) for k in ["data", "field", "ray"]]
    z = read("future", store)
    m = o["lag"][f["i"]] == 0
    i, j = f["i"][m], f["j"][m]
    u = o["u"][i]
    v = o["v"][i]
    row = np.searchsorted(z["index"], i)
    np.testing.assert_array_equal(z["index"][row], i)
    alt = rotate(o["live"])
    x = o["x"].astype(float)
    out = dict(
        i=i,
        j=j,
        u=u,
        multi=f["multiple"][m],
        both=f["multiple"][m] & (o["live"].reshape(-1, 2, 5).sum(2)[i, u // 5] > 1),
    )

    def look(a, b, p, end):
        eye = x[i, -1, a, 2:5].copy()
        eye[:, 2] += 64 - 18 * x[i, -1, a, 7]
        target = x[i, -1, b, 2:5].copy()
        target[:, 2] += 45 - 14 * x[i, -1, b, 7]
        return project(axis(x[:, end])[i, p], unit(target - eye))

    def sight(a, b):
        clear = ray["wall"][i, a, b] & ~ray["smoke"][i, a, b]
        return clear * (1 - ray["flash"][i, a] / 2).clip(0, 1)

    for tag, end in [("now", -1), ("old", 1), ("pre", 0), ("swap", -1)]:
        cols = []
        for a, b in [(j, u), (u, j)]:
            p = alt[i, a] if tag == "swap" else a
            angle = look(a, b, p, end)
            if tag == "now":
                np.testing.assert_allclose(angle, ray["angle"][i, a, b], atol=0.03)
            focus = np.exp(-angle / 15)
            cols.extend([focus, focus * sight(a, b)])
        out[tag] = np.column_stack(cols)
    out["source"] = np.c_[look(u, v, u, -1) / 180, look(j, v, j, -1) / 180]
    out["state"] = f["state"][m]
    out["damage"] = f["damage"][m]
    for tag, a, b in [("cue", j, u), ("wrong", alt[i, j], alt[i, u])]:
        out[tag] = np.c_[o["cue"][i, -8:, a].any(1), o["cue"][i, :-8, a].any(1), o["cue"][i, :-8, b].any(1)]
    out["sent"] = f["delay"][m]
    out["taken"] = hits(o, i, u, j)[1]
    out["death"] = death_time(o, i, j)
    out["trade"] = np.where(f["reply"][m], o["reply"][i], 9999)
    out["open"] = sight(j, u) > 0
    steps = z["steps"][1:]
    for tag, a, b in [("own", j, u), ("rival", u, j)]:
        ok = z["wall"][row, 1:, a, b] & ~z["smoke"][row, 1:, a, b] & (z["flash"][row, 1:, a] < 0.3)
        angle = z["angle"][row, 1:, a, b]
        for deg in [5, 12, 25]:
            yes = ok & (angle <= deg)
            dt = np.where(yes[:, 1:] & yes[:, :-1], steps[1:], 9999).min(1)
            out[tag + str(deg)] = dt
    np.savez(store("field"), **out)


if __name__ == "__main__":
    main()
