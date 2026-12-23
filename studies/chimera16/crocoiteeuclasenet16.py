"""Predict earliest lethal pairs with a clean warning interval."""

import numpy as np
from crocoiteazuriteduel16 import OUT, degrees
from crocoitekyanitenet16 import FILE as NET
from crocoitekyanitenet16 import LABEL, ROOT, build, development, fit, g, sample, torch
from crocoitekyanitereact16 import response

FILE = ROOT / "crocoiteeuclasenet-local.npz"


def prior(z, a):
    q, u, v = a["q"], a["u"], a["v"]
    s = a["s"]
    with np.load(OUT / "popfire-local.npz") as f:
        r, t, src, dst, gun, kind, hp = f["events"].T
    ok = (src >= 0) & (dst >= 0) & (gun == 1) & (kind == 0) & (hp > 0) & (src // 5 != dst // 5)

    def key(r, p, w):
        return (r.astype(np.int64) * 100 + np.minimum(p, w) * 10 + np.maximum(p, w)) * 10**7

    log = np.sort(key(r[ok], src[ok], dst[ok]) + t[ok])
    base = key(z["r"][s[q]], u, v)
    end = z["t"][s[q]] + 32
    assert end.max() < 10**7
    damage = np.searchsorted(log, base + end, "right") > np.searchsorted(log, base + z["start"][s[q]])
    frames = []
    for j in range(1, 9):
        x = z["x"][s, j]
        sight = z["view"][s, j - 1] & (degrees(x) <= 45) & (x[:, :, 14, None] <= 0)
        frames.append(sight[q, u, v] | sight[q, v, u])
    seen = np.column_stack(frames)
    return damage, seen


def targets(z, a):
    s = a["s"]
    damage, seen = prior(z, a)
    with np.load(NET) as f, np.load(LABEL) as b:
        np.testing.assert_array_equal(s, f["s"])
        y = f["target"].sum(2)
        lag = np.minimum(b["hit"], b["back"]).reshape(-1, 40)
        line = b["look"] | b["reply"]
        np.testing.assert_array_equal(seen[:, -1], line[:, 0])
        first = np.where(line, b["off"], 999).min(1).reshape(-1, 40)
        safe = ~damage.reshape(-1, 40)
        clean = safe & ~seen.any(1).reshape(-1, 40)
        fresh = (lag >= 64) & safe
        clear = fresh & clean & (first >= 64)
        return dict(
            s=s,
            lag=lag,
            first=first,
            safe=safe,
            clean=clean,
            y=y,
            fresh=fresh * y,
            clear=clear * y,
            trade=f["target"][:, :, 1],
            time=f["time"],
            history=seen,
        )


def main():
    torch.use_deterministic_algorithms(True)
    z = sample()
    a, make = build(z)
    d = development()[0]
    out = targets(z, a)
    s = out["s"]
    print(out["fresh"].sum(), out["clear"].sum(), (~out["safe"]).sum(), flush=True)
    design = response(z, a, True)
    for split, (tr, te) in g.clocks(d, dict(r=np.array([], int)), z["r"]):
        for mode in ("event", "vision", "base", "reverse", "wrong", "solo", "early", "mislink", "direct", "fresh"):
            spatial = {"base": "base", "reverse": "reverse", "solo": "solo", "mislink": "wrong"}.get(mode, "mute")
            b = make(spatial)
            cue = design(mode if mode in ("vision", "early", "wrong") else "event")
            x = np.c_[b[:, :-48], b[:, -12:], cue, out["history"], out["safe"].ravel()].astype("f")
            y = out["y"]
            goal = out["fresh"] if mode == "fresh" else out["clear"]
            target = np.stack([y - goal, goal], 2)
            if mode == "direct":
                target[:, :, 0] = 0
            out[split + "_" + mode] = fit(x.reshape(len(s), 40, -1), target, tr[:, s], te[:, s], 677)
            print(split, mode, flush=True)
    np.savez(FILE, **out)


if __name__ == "__main__":
    main()
